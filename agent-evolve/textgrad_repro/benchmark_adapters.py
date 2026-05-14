from __future__ import annotations

import atexit
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import random
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_EVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_EVOLVE_ROOT))

from agent.loop import AgentLoop
from agent.skills import SkillLoader
from environment import EnvironmentRuntime
from environment.tasks import resolve_runtime_task


def _clwebbench_task_number(task_id: str) -> int | None:
    try:
        return int(str(task_id).rsplit("_", 1)[-1])
    except (TypeError, ValueError):
        return None


def _clwebbench_split_bounds(env_name: str, split: str) -> tuple[int | None, int | None]:
    normalized_split = (split or "all").strip().lower()
    if normalized_split in {"all", "full", "*"}:
        return None, None
    if env_name in {"corpdesk", "shopping"}:
        if normalized_split == "train":
            return 1, 100
        if normalized_split == "test":
            return 101, None
    raise ValueError(f"Unsupported CLWebBench split={split!r} for env={env_name!r}")


def _filter_clwebbench_task_ids(task_ids: list[str], *, env_name: str, split: str) -> list[str]:
    lo, hi = _clwebbench_split_bounds(env_name, split)
    if lo is None and hi is None:
        return task_ids
    filtered: list[str] = []
    for task_id in task_ids:
        number = _clwebbench_task_number(task_id)
        if number is None:
            continue
        if lo is not None and number < lo:
            continue
        if hi is not None and number > hi:
            continue
        filtered.append(task_id)
    return filtered


@dataclass
class EpisodeResult:
    benchmark: str
    pool: str
    episode_index: int
    task_key: str
    task_prompt: str
    score: float
    status_line: str
    evidence: list[str]
    final_response: str
    trace_summary: str
    tool_call_count: int
    metrics: dict[str, Any]


_ENV_COND = threading.Condition(threading.RLock())
_ACTIVE_ENV: dict[str, dict[str, Any]] = {}
# Per-thread {key: {"value": v, "count": n}} mirroring _ACTIVE_ENV but
# scoped to one thread. Needed so nested same-value `with` blocks correctly
# refcount: inner exit must NOT remove the key while the outer still holds
# it. Without this refcount, a later same-thread enter with a different
# value would (incorrectly) pass the self-conflict check then deadlock on
# its own ``wait_for`` (because globally the key is still _ACTIVE_ENV held
# by the outer scope).
_THREAD_HELD = threading.local()


def _thread_held() -> dict[str, dict[str, Any]]:
    held = getattr(_THREAD_HELD, "held", None)
    if held is None:
        held = {}
        _THREAD_HELD.held = held
    return held


def _reset_thread_held_after_fork() -> None:
    # After fork(), the child has only one thread (the one that called fork).
    # Three problems to fix:
    #   1. _ENV_COND.RLock may be inherited LOCKED if another parent thread
    #      held it at fork time → child would deadlock on next acquire.
    #      Replace with a fresh unlocked Condition.
    #   2. _ACTIVE_ENV holds phantom entries from parent threads that don't
    #      exist in child → no one will release them. Worse, the os.environ
    #      values they set are still there. Restore os.environ to the
    #      pre-context state for each phantom entry, then clear.
    #   3. _THREAD_HELD for the surviving thread may be stale (the thread's
    #      pre-fork held state is still relevant, but if we drop the global
    #      _ACTIVE_ENV we should also drop the local held to stay consistent).
    global _ENV_COND
    try:
        for k, entry in list(_ACTIVE_ENV.items()):
            old = entry.get("old")
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
        _ACTIVE_ENV.clear()
    except Exception:
        pass
    try:
        # Use .clear() not reassign — any existing stack frames in child
        # may already hold a reference to the old dict (captured as a
        # local var by ``temporary_environ`` at enter time). Reassigning
        # leaves their reference pointing at the stale outer-context
        # entry; .clear() mutates in place so all references see empty.
        if hasattr(_THREAD_HELD, "held"):
            _THREAD_HELD.held.clear()
    except Exception:
        pass
    try:
        _ENV_COND = threading.Condition(threading.RLock())
    except Exception:
        pass


# Register the after-fork-in-child hook once at import time. No-op on
# platforms without os.register_at_fork (e.g., Windows).
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_thread_held_after_fork)


def _episode_cache_path(
    cache_dir: Path,
    *,
    benchmark: str,
    pool: str,
    episode_index: int,
    extra_prompt: str,
    max_turns: int,
) -> Path:
    """Stable cache filename keyed by (pool, episode, prompt+max_turns).

    Hashing the (extra_prompt, max_turns) tuple ensures that episodes re-runs
    after a prompt update do *not* hit a stale cache entry. The filename
    embeds the integer episode index for human readability.
    """
    payload = json.dumps(
        {"prompt": extra_prompt, "max_turns": max_turns},
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return cache_dir / benchmark / pool / f"ep{episode_index:04d}_p{digest}.json"


def _load_cached_episode(path: Path) -> EpisodeResult | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return EpisodeResult(**data)
    except Exception:
        return None


def _save_cached_episode(path: Path, result: EpisodeResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


@contextmanager
def temporary_environ(overrides: dict[str, str | None]) -> Iterator[None]:
    """Thread-safe context manager that temporarily mutates ``os.environ``.

    Why a lock: ``os.environ`` is process-global. The pre-2026-05-05 version
    of this function naively saved/restored per-call, which produced a silent
    race when multiple ThreadPool workers entered concurrently:

    - Thread A enters → sets ``TB_SPLIT=train``
    - Thread B enters → saves "train" (A's value), sets "train" again
    - Thread A exits → restores **None** (its captured "old"), clearing env
    - Thread B continues running ``agent.run()`` but env now has no
      TB_SPLIT → ``TaskEnvironment.reset()`` reads None → wrong dataset
      path → ``docker-compose.yaml not found`` → episode fails silently
      with score=0

    Symptom: 96% of GEPA fitness evals on wolf 2026-05-05 ``compose_yaml_missing``
    despite ``EnvironmentRuntime.task_registry`` already isolated per runtime.

    Fix (value-aware refcount): same key+same value can re-enter (count++);
    same key+different value blocks (``wait_for``) until the holder exits.
    Restore only when the last holder exits.

    Cost model:
      - Single-threaded / no contention: ~sub-µs RLock acquire +
        wait_for predicate eval, i.e. negligible vs minute-scale episodes.
      - Same-key same-value concurrency: full parallelism, lock held only
        for ~µs at enter/exit.
      - Same-key DIFFERENT-value concurrency: serialized for the entire
        ``with`` block (i.e. the whole episode), trading throughput for
        correctness. This is intentional — race-corrupted data is worse
        than slow data.

    Self-conflict detection: a thread that re-enters with a different
    value for a key it already holds raises ``RuntimeError`` immediately
    rather than deadlocking on its own ``wait_for``.

    Backward compatible: API identical; legacy single-threaded callers
    behave exactly as before.
    """
    # Snapshot at entry so caller mutations to ``overrides`` after we yield
    # cannot corrupt our predicate / update / restore logic.
    items: tuple[tuple[str, str | None], ...] = tuple(overrides.items())

    # Validate value types up-front (str or None). A late TypeError inside
    # the mutation loop would partial-write env vars and leak refcounts.
    for k, v in items:
        if v is not None and not isinstance(v, str):
            raise TypeError(
                f"temporary_environ value for key={k!r} must be str or None, got {type(v).__name__}"
            )

    held = _thread_held()
    # Same-thread self-conflict guard: if THIS thread already holds key=k
    # with a different value, we'd block on wait_for waiting for ourselves.
    # Use the held refcount dict, not just key-presence, so same-value
    # nesting decrements correctly without erasing outer-scope state.
    for k, v in items:
        h_entry = held.get(k)
        if h_entry is not None and h_entry["value"] != v:
            raise RuntimeError(
                f"temporary_environ self-conflict: thread already holds "
                f"{k!r}={h_entry['value']!r}, cannot nest with {k!r}={v!r}"
            )

    # Track which keys we incremented so finally can decrement exactly those
    # — even if mutation partially fails.
    incremented: list[str] = []
    with _ENV_COND:
        # Wait until every key is either absent globally or already pinned
        # to OUR desired value (cross-thread compat). Skip wait for keys
        # this thread itself holds — those are guaranteed compatible by
        # the self-conflict check above.
        _ENV_COND.wait_for(
            lambda: all(
                (k in held)
                or (k not in _ACTIVE_ENV)
                or (_ACTIVE_ENV[k]["value"] == v)
                for k, v in items
            )
        )
        try:
            for k, v in items:
                entry = _ACTIVE_ENV.get(k)
                if entry is None:
                    old = os.environ.get(k)
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
                    _ACTIVE_ENV[k] = {"value": v, "old": old, "count": 1}
                else:
                    entry["count"] += 1
                # Per-thread refcount (separate from global _ACTIVE_ENV count).
                h_entry = held.get(k)
                if h_entry is None:
                    held[k] = {"value": v, "count": 1}
                else:
                    h_entry["count"] += 1
                incremented.append(k)
        except Exception:
            # Roll back partial mutation before raising. Mirror the finally
            # block's logic, but only for keys we successfully touched.
            _release_keys(incremented, held)
            _ENV_COND.notify_all()
            raise
    try:
        yield
    finally:
        with _ENV_COND:
            restored_any = _release_keys(incremented, held)
            # Only notify if we actually freed a key globally — avoids
            # spurious wake-ups when count just decremented but key is
            # still held by other threads or other nested holders.
            if restored_any:
                _ENV_COND.notify_all()


def _release_keys(keys: list[str], held: dict[str, dict[str, Any]]) -> bool:
    """Decrement refcounts for ``keys`` in both per-thread ``held`` and
    global ``_ACTIVE_ENV``; restore os.environ on global count==0.

    Caller must hold ``_ENV_COND``. Returns True if at least one global
    entry was freed (so caller can decide whether to notify_all).

    The per-thread ``held`` dict is the source of truth for ownership:
    we only touch the global entry if THIS thread previously incremented
    it (i.e. ``held`` had a positive count for that key). This guards
    against the post-fork pathological case where the inherited
    ``incremented`` list still names a key, but the fork hook has
    cleared this thread's ``held`` (and another thread in the child has
    since started a new ``temporary_environ`` block on the same key).
    Without this guard, the inherited finally would corrupt that other
    thread's _ACTIVE_ENV entry.
    """
    restored_any = False
    for k in keys:
        h_entry = held.get(k)
        if h_entry is None:
            # We don't own this entry (e.g., fork-cleared state). Skip
            # both per-thread and global decrement — the actual holder
            # will release in due course.
            continue
        h_entry["count"] -= 1
        if h_entry["count"] <= 0:
            del held[k]
        entry = _ACTIVE_ENV.get(k)
        if entry is None:
            # Should not happen given our refcount discipline; defend
            # against double-release / external mutation.
            continue
        entry["count"] -= 1
        if entry["count"] <= 0:
            old = entry["old"]
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
            del _ACTIVE_ENV[k]
            restored_any = True
    return restored_any


def summarize_trace(trace: Any, status_line: str, evidence: list[str], score: float) -> str:
    tool_lines: list[str] = []
    for idx, call in enumerate((getattr(trace, "tool_calls_log", []) or [])[-8:], start=1):
        args = call.get("args", {})
        args_preview = json.dumps(args, ensure_ascii=False)[:180]
        result_preview = str(call.get("result_preview", ""))[:240]
        tool_lines.append(
            f"{idx}. tool={call.get('tool')} args={args_preview} result={result_preview}"
        )
    tool_block = "\n".join(tool_lines) if tool_lines else "(no tool calls)"
    final_response = str(getattr(trace, "final_response", "") or "")
    return (
        f"score={score:.4f}\n"
        f"status={status_line}\n"
        f"evidence={json.dumps(evidence, ensure_ascii=False)}\n"
        f"tool_calls={len(getattr(trace, 'tool_calls_log', []) or [])}\n"
        f"final_response={final_response[:1000]}\n"
        f"recent_tools:\n{tool_block}"
    )


def extract_last_env_step_result(trace: Any) -> dict[str, Any]:
    for call in reversed(getattr(trace, "tool_calls_log", []) or []):
        if call.get("tool") != "env_step":
            continue
        try:
            return json.loads(call.get("result_preview", "{}"))
        except Exception:
            return {}
    return {}


class BenchmarkAdapter:
    """Base class for benchmark adapters.

    Pool semantics (uniform across adapters):
    - ``train``: training pool (DE/Reflexion fitness rollouts).
    - ``val``:   validation pool — for model selection without peeking at test.
    - ``test``:  held-out test pool — final reported number.
    - ``full``:  entire held-out pool (= val ∪ test) — the original
                 benchmark eval pool, kept for backward compat.
    - ``eval``:  legacy alias retained because earlier callers and the
                 collaborator's textgrad/gepa runners pass ``pool="eval"``.
                 By default treated as ``full``; SWEBench keeps its own
                 mapping (``eval`` → in-distribution ``val.jsonl``) via
                 ``_pool_map``.

    Default val/test sub-split (``val_fraction=0.5``, ``val_seed=42``)
    applies to adapters whose env iterates a single test pool (OmniMath,
    TerminalBench, ...): ``val`` = first ``_val_size()`` episodes, ``test``
    = remaining episodes. Adapters with explicit val/test data files
    (SWEBench) or task-id pinning (CLWebBench) handle the split in their
    own ``env_for_pool`` / ``task_for_episode`` and override
    ``_effective_episode_index`` to skip the shift.
    """

    name: str = ""
    val_fraction: float = 0.5
    val_seed: int = 42

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        raise NotImplementedError

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        raise NotImplementedError

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        return self.task_for_episode(pool, episode_index)

    def _full_test_size(self) -> int:
        """Total size of the held-out pool (val + test combined). Override
        per-adapter when ``val``/``test`` should sub-split a single env data
        file. Returning 0 disables the shift in ``_effective_episode_index``.
        """
        return 0

    def _val_size(self) -> int:
        return int(self._full_test_size() * self.val_fraction)

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        """Translate user's pool-relative ``episode_index`` into the env's
        full-pool index. Default shifts ``test`` by ``_val_size()`` so that
        ``val`` and ``test`` come from disjoint slices of the underlying
        held-out pool; train/val/full/eval pass through.

        Adapters that resolve val/test via separate data files or task-id
        pinning should override this to ``return episode_index``.
        """
        if pool == "test" and self._full_test_size() > 0:
            return self._val_size() + episode_index
        return episode_index

    def run_episode(
        self,
        *,
        pool: str,
        episode_index: int,
        extra_prompt: str,
        max_turns: int,
        skills_dir: Path,
    ) -> EpisodeResult:
        env_overrides = self.env_for_pool(pool)
        effective_index = self._effective_episode_index(pool, episode_index)
        task_name = self.task_for_episode(pool, episode_index)

        with temporary_environ(env_overrides):
            runtime_handler = resolve_runtime_task(task_name)
            if runtime_handler is None:
                raise RuntimeError(f"Could not resolve runtime task for {task_name!r}")

            env_rt = EnvironmentRuntime(active_task=runtime_handler.name)
            agent = AgentLoop(
                skill_loader=SkillLoader(skills_dir=skills_dir),
                environment_runtime=env_rt,
                max_turns=max_turns,
                verbose=False,
            )
            base_prompt = agent.system_prompt
            agent.system_prompt = (
                f"{base_prompt}\n\n"
                "Additional benchmark strategy instructions:\n"
                f"{extra_prompt.strip()}\n"
            )

            task_prompt = runtime_handler.build_episode_task(effective_index)
            trace = agent.run(task_prompt)
            score = float(runtime_handler.extract_outcome(trace) or 0.0)
            status_line = runtime_handler.format_episode_status(trace) or ""
            evidence = []
            if getattr(runtime_handler, "build_evidence", None):
                build_evidence = getattr(runtime_handler, "build_evidence")
                if callable(build_evidence):
                    evidence = list(build_evidence(trace) or [])
            trace_summary = summarize_trace(trace, status_line, evidence, score)
            metrics = extract_last_env_step_result(trace)

        return EpisodeResult(
            benchmark=self.name,
            pool=pool,
            episode_index=episode_index,
            task_key=self.task_key_for_episode(pool, episode_index),
            task_prompt=task_prompt,
            score=score,
            status_line=status_line,
            evidence=evidence,
            final_response=str(getattr(trace, "final_response", "") or ""),
            trace_summary=trace_summary,
            tool_call_count=len(getattr(trace, "tool_calls_log", []) or []),
            metrics=metrics,
        )


class OmniMathAdapter(BenchmarkAdapter):
    name = "omni_math"
    val_seed = 12345

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        split = "train" if pool == "train" else "test"
        return {"OMNI_MATH_SPLIT": split, "OMNI_MATH_SHUFFLE": "0"}

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        split = "train" if pool == "train" else "test"
        return f"omni_math:{split}"

    def _full_test_size(self) -> int:
        if not hasattr(self, "_cached_test_size"):
            path = AGENT_EVOLVE_ROOT / "environment/tasks/omni_math/dataset/omni_math_test.jsonl"
            try:
                with open(path, encoding="utf-8") as f:
                    self._cached_test_size = sum(1 for ln in f if ln.strip())
            except Exception:
                self._cached_test_size = 0
        return self._cached_test_size

    def _val_size(self) -> int:
        return min(50, self._full_test_size())

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        if pool == "train":
            return episode_index

        total = self._full_test_size()
        if total <= 0:
            return episode_index

        if not hasattr(self, "_cached_eval_order"):
            rng = random.Random(self.val_seed)
            order = list(range(total))
            rng.shuffle(order)
            self._cached_eval_order = order

        order = self._cached_eval_order
        if pool == "val":
            mapped = order[: self._val_size()]
        elif pool == "test":
            mapped = order[self._val_size() :]
        else:
            mapped = order

        if not mapped:
            raise IndexError(f"No Omni-MATH episodes available for pool={pool!r}")
        if episode_index < 1 or episode_index > len(mapped):
            raise IndexError(
                f"Omni-MATH episode_index out of range for pool={pool!r}: "
                f"{episode_index} > {len(mapped)}"
            )
        # Runtime expects 1-based episode indices and now resolves them via
        # sample_index=episode_index-1 into the local split file.
        return mapped[episode_index - 1] + 1

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        if pool == "train":
            return self.task_for_episode(pool, episode_index)
        sample_index = self._effective_episode_index(pool, episode_index) - 1
        return f"omni_math:test:{sample_index}"


class IFBenchAdapter(BenchmarkAdapter):
    """IFBench (Allen AI) — single-turn instruction following.

    Uses three explicit data files produced by
    ``environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py``:

    - ``ifbench_train.jsonl``  (100 prompts) — DE / Reflexion / TextGrad / GEPA train pool
    - ``ifbench_val.jsonl``    ( 15 prompts) — small-val for prompt selection
    - ``ifbench_test.jsonl``   ( 35 prompts) — held-out final-test pool

    Because the val and test pools live in **separate** files (just
    like SWE-Bench), ``_effective_episode_index`` returns the
    pool-relative index unchanged — no ``_full_test_size`` shifting
    needed. ``full`` and ``eval`` route to the deduped ``ifbench_full``
    pool (300 prompts) so callers that want the whole upstream set
    (e.g. cross-checking against the IFBench paper) can still get it.
    """

    name = "ifbench"

    _SUPPORTED_SPLITS = {"train", "val", "test", "full"}

    _POOL_MAP = {
        "train": "train",
        "val": "val",
        "test": "test",
        "full": "full",
        "eval": "test",
    }

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or (AGENT_EVOLVE_ROOT / "environment/tasks/ifbench/dataset")
        # Lazy per-split prompt-key cache so ``task_key_for_episode``
        # can return the upstream IFBench ``key`` instead of the
        # opaque ``ifbench:<split>``. The episode_cache filename
        # tracks (pool, ep, prompt+max_turns) already, so a stable
        # human-readable key is just diagnostic — it shows up in the
        # baseline-runner result JSONs and helps cross-reference
        # against the IFBench paper's per-instruction tables.
        self._key_cache: dict[str, list[str]] = {}

    def _resolve_split(self, pool: str) -> str:
        resolved = self._POOL_MAP.get(pool, pool)
        if resolved not in self._SUPPORTED_SPLITS:
            supported = ", ".join(sorted(self._SUPPORTED_SPLITS))
            raise ValueError(
                f"IFBenchAdapter: pool {pool!r} resolved to {resolved!r} which is not "
                f"a supported IFBench split ({supported}). Pass a concrete split or "
                f"set IFBENCH_SPLIT in the environment."
            )
        return resolved

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        split = self._resolve_split(pool)
        return {
            "IFBENCH_SPLIT": split,
            # Reset shuffle/seed so the rollout is deterministic per
            # episode_index — Reflexion's trial loop and EvoPrompt's
            # fitness sampling both rely on (pool, episode_index)
            # mapping back to the same prompt across rollouts.
            "IFBENCH_SHUFFLE": "0",
        }

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        return f"ifbench:{self._resolve_split(pool)}"

    def _load_keys(self, split: str) -> list[str]:
        if split in self._key_cache:
            return self._key_cache[split]
        candidates = [
            self.data_dir / f"ifbench_{split}.jsonl",
            self.data_dir / f"{split}.jsonl",
        ]
        if split == "full":
            candidates.append(self.data_dir / "ifbench_full.jsonl")
            candidates.append(self.data_dir / "ifbench_upstream.jsonl")
        keys: list[str] = []
        for path in candidates:
            if not path.exists():
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        raw = row.get("key")
                        keys.append(str(raw) if raw not in (None, "") else f"idx_{len(keys)}")
                break
            except Exception:
                # Cache failure is non-fatal — fall back to opaque keys.
                break
        self._key_cache[split] = keys
        return keys

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        split = self._resolve_split(pool)
        keys = self._load_keys(split)
        if not keys:
            return f"ifbench:{split}:{episode_index}"
        # Episode indices are 1-based per the framework convention.
        return f"ifbench:{split}:{keys[(episode_index - 1) % len(keys)]}"

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        # IFBench has separate per-split data files (not a single test
        # pool to sub-split), so the env's episode_index is already
        # pool-relative — no shift needed.
        return episode_index


class IFEvalAdapter(BenchmarkAdapter):
    """IFEval (Google) — single-turn instruction following.

    Sister adapter to ``IFBenchAdapter``: identical structure, just
    different vendored verifier (``ifeval_lib`` vs ``ifbench_lib``)
    and a different upstream prompt set. Used primarily as the OOD
    target for IFBench-evolved skills (instruction following with
    constraint families the agent never trained against).

    Files (produced by
    ``environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py``):
    - ``ifeval_train.jsonl``  (200 prompts) — exists for symmetry with
      the rest of the framework so the five baseline runners can use
      IFEval too; the OOD eval scripts only ever read ``test``.
    - ``ifeval_val.jsonl``    ( 50 prompts)
    - ``ifeval_test.jsonl``   (100 prompts) — held-out OOD pool
                                              (seed=12345).
    - ``ifeval_full.jsonl``   (541 prompts) — entire upstream pool.
    """

    name = "ifeval"

    _SUPPORTED_SPLITS = {"train", "val", "test", "full"}
    _POOL_MAP = {
        "train": "train",
        "val": "val",
        "test": "test",
        "full": "full",
        "eval": "test",
    }

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or (AGENT_EVOLVE_ROOT / "environment/tasks/ifeval/dataset")
        self._key_cache: dict[str, list[str]] = {}

    def _resolve_split(self, pool: str) -> str:
        resolved = self._POOL_MAP.get(pool, pool)
        if resolved not in self._SUPPORTED_SPLITS:
            supported = ", ".join(sorted(self._SUPPORTED_SPLITS))
            raise ValueError(
                f"IFEvalAdapter: pool {pool!r} resolved to {resolved!r} which is not "
                f"a supported IFEval split ({supported}). Pass a concrete split or "
                f"set IFEVAL_SPLIT in the environment."
            )
        return resolved

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        split = self._resolve_split(pool)
        return {
            "IFEVAL_SPLIT": split,
            "IFEVAL_SHUFFLE": "0",
        }

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        return f"ifeval:{self._resolve_split(pool)}"

    def _load_keys(self, split: str) -> list[str]:
        if split in self._key_cache:
            return self._key_cache[split]
        candidates = [
            self.data_dir / f"ifeval_{split}.jsonl",
            self.data_dir / f"{split}.jsonl",
        ]
        if split == "full":
            candidates.append(self.data_dir / "ifeval_full.jsonl")
            candidates.append(self.data_dir / "ifeval_upstream.jsonl")
        keys: list[str] = []
        for path in candidates:
            if not path.exists():
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        raw = row.get("key")
                        keys.append(str(raw) if raw not in (None, "") else f"idx_{len(keys)}")
                break
            except Exception:
                break
        self._key_cache[split] = keys
        return keys

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        split = self._resolve_split(pool)
        keys = self._load_keys(split)
        if not keys:
            return f"ifeval:{split}:{episode_index}"
        return f"ifeval:{split}:{keys[(episode_index - 1) % len(keys)]}"

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        return episode_index


class _AlpacaEvalAdapterBase(BenchmarkAdapter):
    """Shared logic for the two AlpacaEval variants.

    Same pool↔file mapping policy as IFBench / IFEval (separate
    train/val/test files produced by ``prepare_alpaca_eval_dataset.py``).
    Subclasses pin the variant + the runtime task prefix.
    """

    _SUPPORTED_SPLITS = {"train", "val", "test", "full"}
    _POOL_MAP = {
        "train": "train",
        "val": "val",
        "test": "test",
        "full": "full",
        "eval": "test",
    }
    variant: str = ""  # subclass override: "alpaca_eval" or "alpaca_eval_2"

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or (
            AGENT_EVOLVE_ROOT / "environment/tasks/alpaca_eval/dataset"
        )
        self._key_cache: dict[str, list[str]] = {}

    def _resolve_split(self, pool: str) -> str:
        resolved = self._POOL_MAP.get(pool, pool)
        if resolved not in self._SUPPORTED_SPLITS:
            supported = ", ".join(sorted(self._SUPPORTED_SPLITS))
            raise ValueError(
                f"{type(self).__name__}: pool {pool!r} resolved to {resolved!r} "
                f"which is not a supported AlpacaEval split ({supported}). Pass a "
                f"concrete split or set ALPACAEVAL_SPLIT in the environment."
            )
        return resolved

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        split = self._resolve_split(pool)
        return {
            "ALPACAEVAL_VARIANT": self.variant,
            "ALPACAEVAL_SPLIT": split,
            "ALPACAEVAL_SHUFFLE": "0",
        }

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        return f"{self.variant}:{self._resolve_split(pool)}"

    def _load_keys(self, split: str) -> list[str]:
        cache_key = f"{self.variant}:{split}"
        if cache_key in self._key_cache:
            return self._key_cache[cache_key]
        candidates = [
            self.data_dir / f"{self.variant}_{split}.jsonl",
            self.data_dir / f"{split}.jsonl",
        ]
        if split == "full":
            candidates.append(self.data_dir / f"{self.variant}_full.jsonl")
        keys: list[str] = []
        for path in candidates:
            if not path.exists():
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        raw = row.get("id")
                        keys.append(str(raw) if raw not in (None, "") else f"idx_{len(keys)}")
                break
            except Exception:
                break
        self._key_cache[cache_key] = keys
        return keys

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        split = self._resolve_split(pool)
        keys = self._load_keys(split)
        if not keys:
            return f"{self.variant}:{split}:{episode_index}"
        return f"{self.variant}:{split}:{keys[(episode_index - 1) % len(keys)]}"

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        return episode_index


class AlpacaEvalAdapter(_AlpacaEvalAdapterBase):
    """AlpacaEval 1.0 — head-to-head vs. text-davinci-003."""

    name = "alpaca_eval"
    variant = "alpaca_eval"


class AlpacaEval2Adapter(_AlpacaEvalAdapterBase):
    """AlpacaEval 2.0 — head-to-head vs. gpt-4-1106-preview (much harder)."""

    name = "alpaca_eval_2"
    variant = "alpaca_eval_2"


class TerminalBenchAdapter(BenchmarkAdapter):
    """Pool-aware Terminal-Bench adapter.

    Pool routing:
    - ``train`` / ``val``      : TB-1 (env=terminal_bench, TB_SPLIT=train). Both
                                 names map to the same TB-1 train pool — Phase A
                                 wrappers historically passed either name when
                                 they meant "TB-1 training data". Kept exactly
                                 as-is for backward compat.
    - ``test`` / ``full`` / ``eval`` : LEGACY TB-2 routing. Reads the full
                                 88-task ``data/test_instances.jsonl``. ``test``
                                 still triggers the base-class ``_val_size()=44``
                                 shift (rows 44..87) — older Phase A wrappers
                                 expect that exact slice.
    - ``val18`` / ``test70``   : Paper-grade held-out OOD split (locked
                                 seed=12345, val_frac=0.2; manifest at
                                 ``data/eval_split/manifest.json``). val18 = 18
                                 task_ids, test70 = 70 task_ids, disjoint by
                                 construction. Routes to TB-2 via per-pool view
                                 dirs containing only the chosen subset, so the
                                 env's ``TB2_SPLIT=test`` reader sees the right
                                 rows without any env code change.
    """

    name = "terminal_bench"

    _TB2_DATA_DIR = AGENT_EVOLVE_ROOT / "environment/tasks/terminal_bench_2/data"
    _TB2_EVAL_SPLIT_DIR = _TB2_DATA_DIR / "eval_split"
    # New paper-grade pools — disjoint task_id subsets of TB-2 holdout.
    _SUBSET_POOLS = {"val18": "val_instances.jsonl", "test70": "test_instances.jsonl"}
    # All accepted pool names. Mirrors ``SWEBenchAdapter._SUPPORTED_POOLS``: any
    # pool name not in this set hard-fails to surface typos early instead of
    # silently routing to whichever default branch happens to come first.
    _TB1_POOLS = {"train", "val"}
    _TB2_LEGACY_POOLS = {"test", "full", "eval"}
    _SUPPORTED_POOLS = _TB1_POOLS | _TB2_LEGACY_POOLS | set(_SUBSET_POOLS)

    def __init__(self) -> None:
        # Mirror SWEBenchAdapter's TRAIN_POOL / EVAL_POOL env override pattern
        # so wrappers can redirect the runners' "train" / "val" / "eval" pool
        # names onto the paper-grade val18 / test70 subsets without having to
        # change every runner's CLI.
        self._pool_overrides: dict[str, str] = {}
        if (env_train := os.getenv("TB_TRAIN_POOL", "").strip()):
            self._pool_overrides["train"] = env_train
        if (env_eval := os.getenv("TB_EVAL_POOL", "").strip()):
            # Override both 'val' (intra-step selection signal in textgrad/gepa)
            # and 'eval' (legacy alias used by some runners' resolve_eval_split).
            self._pool_overrides["val"] = env_eval
            self._pool_overrides["eval"] = env_eval

    def _resolve_pool(self, pool: str) -> str:
        """Apply TB_TRAIN_POOL / TB_EVAL_POOL env overrides. Validates the
        post-override pool name; the validation against ``_SUPPORTED_POOLS``
        catches typos in env-var values too (e.g. ``TB_EVAL_POOL=val_18``).
        """
        resolved = self._pool_overrides.get(pool, pool)
        self._check_pool(resolved)
        return resolved

    def _check_pool(self, pool: str) -> None:
        if pool not in self._SUPPORTED_POOLS:
            supported = ", ".join(sorted(self._SUPPORTED_POOLS))
            raise ValueError(
                f"TerminalBenchAdapter: pool {pool!r} is not supported. "
                f"Valid pools: {supported}"
            )

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        pool = self._resolve_pool(pool)
        if pool in self._TB1_POOLS:
            return {"TB_SPLIT": "train"}
        if pool in self._SUBSET_POOLS:
            view_dir = self._ensure_subset_view_dir(pool)
            return {
                "TB2_LOCAL_DATASET": str(view_dir),
                "TB2_SPLIT": "test",
            }
        # Legacy TB-2 routing: ``test`` / ``full`` / ``eval`` continue to read
        # the default 88-task TB-2 test pool.
        return {"TB2_SPLIT": "test"}

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        pool = self._resolve_pool(pool)
        if pool in self._TB1_POOLS:
            return "terminal_bench"
        return "terminal_bench_2"

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        pool = self._resolve_pool(pool)
        # val18 / test70 each map onto their own jsonl (already pool-relative);
        # the base-class val/test shift would overshoot, so skip it here.
        if pool in self._SUBSET_POOLS:
            return episode_index
        return super()._effective_episode_index(pool, episode_index)

    def _full_test_size(self) -> int:
        if not hasattr(self, "_cached_test_size"):
            # Legacy pool size = TB-2 full holdout (88 tasks).
            path = self._TB2_DATA_DIR / "test_instances.jsonl"
            try:
                with open(path, encoding="utf-8") as f:
                    self._cached_test_size = sum(1 for ln in f if ln.strip())
            except Exception:
                self._cached_test_size = 0
        return self._cached_test_size

    @classmethod
    def _ensure_subset_view_dir(cls, pool: str) -> Path:
        """Create (idempotent, race-safe) a TB-2 ``data/`` view dir whose only
        ``test_instances.jsonl`` is a relative symlink to the val18/test70
        subset.

        The TB-2 env reads ``<TB2_LOCAL_DATASET>/<TB2_SPLIT>_instances.jsonl``
        and only accepts splits in ``("train","test","full")``. Routing val18 /
        test70 through ``TB2_SPLIT=test`` plus a per-pool ``TB2_LOCAL_DATASET``
        keeps the env unchanged while still loading the disjoint subset rows.

        Concurrency: parallel baseline workers may all hit a fresh checkout
        simultaneously. We create the link via ``os.symlink(..., tmp)`` +
        ``os.replace(tmp, link)`` so the publish step is atomic, and we wrap
        the create-or-replace path in a small retry that tolerates
        ``FileExistsError`` and re-checks the final target.
        """
        if pool not in cls._SUBSET_POOLS:
            raise ValueError(f"_ensure_subset_view_dir: unknown subset pool {pool!r}")
        source_name = cls._SUBSET_POOLS[pool]
        source = cls._TB2_EVAL_SPLIT_DIR / source_name
        if not source.exists():
            raise FileNotFoundError(
                f"TerminalBenchAdapter pool={pool!r}: split file missing at {source}. "
                "Re-run the eval-split generator before using val18/test70."
            )
        view_dir = cls._TB2_EVAL_SPLIT_DIR / "views" / pool
        view_dir.mkdir(parents=True, exist_ok=True)
        link = view_dir / "test_instances.jsonl"
        rel_target = os.path.relpath(source, view_dir)

        def _link_target_ok() -> bool:
            try:
                return os.readlink(link) == rel_target if link.is_symlink() else False
            except OSError:
                return False

        # Fast path: link already correct.
        if _link_target_ok():
            return view_dir

        # Atomic publish via os.replace. Use a per-process unique tmp name so
        # concurrent workers don't fight over the same staging path.
        tmp = view_dir / f".test_instances.jsonl.tmp.{os.getpid()}"
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        try:
            os.symlink(rel_target, tmp)
            os.replace(tmp, link)
        except FileExistsError:
            # Another worker raced ahead. Accept their link iff it points at
            # the same target; otherwise fall through to the post-check raise.
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        finally:
            try:
                if tmp.exists() or tmp.is_symlink():
                    tmp.unlink()
            except OSError:
                pass

        if not _link_target_ok():
            raise RuntimeError(
                f"_ensure_subset_view_dir({pool!r}): final link {link} does not "
                f"point at expected target {rel_target!r}."
            )
        return view_dir

    def pool_task_ids(self, pool: str) -> list[str]:
        """Return the ordered task_id list for ``pool``.

        Useful for smoke tests, sanity checks, and disjointness assertions
        without spinning up the env.
        """
        pool = self._resolve_pool(pool)
        if pool in self._SUBSET_POOLS:
            path = self._TB2_EVAL_SPLIT_DIR / self._SUBSET_POOLS[pool]
        elif pool in self._TB2_LEGACY_POOLS:
            # Legacy ``test`` / ``full`` / ``eval`` all read the full 88-task
            # TB-2 holdout. The val_size shift on legacy ``test`` happens at
            # episode-index time, not in the task-id listing.
            path = self._TB2_DATA_DIR / "test_instances.jsonl"
        else:
            # ``train`` / ``val`` route to TB-1, which uses a different env's
            # data files. Listing TB-1 task_ids is out of scope for this
            # adapter — return empty so callers can still introspect without
            # raising.
            return []
        ids: list[str] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tid = row.get("task_id")
                if tid:
                    ids.append(str(tid))
        return ids


_SWEBENCH_CONTAINER_NAME_PREFIX_DEFAULT = "agent-evolve-swebench"


def _swebench_container_filter() -> str:
    """Container name prefix used by ``docker ps --filter name=...``.

    Honors ``SWEBENCH_CONTAINER_PREFIX`` so per-launcher cleanup only kills
    the launcher's own containers (set by baseline launchers in
    ``_common.sh``). Falls back to the legacy global prefix when unset, for
    backward compatibility with scripts that don't set the env var.
    """
    val = os.getenv("SWEBENCH_CONTAINER_PREFIX", "").strip()
    return val or _SWEBENCH_CONTAINER_NAME_PREFIX_DEFAULT


def _kill_orphan_swebench_containers() -> None:
    """Best-effort: kill any leftover ``agent-evolve-swebench-*`` containers.

    Mirrors ``main._cleanup_orphan_containers`` but lives here so the baseline
    runners stay independent of ``main.py``. Used both as an ``atexit`` hook
    (final safety net at script exit) and called explicitly between parallel
    batches by :func:`run_episodes_for_prompt` to mirror the per-batch
    cleanup that ``main._cleanup_orphan_containers`` performs in the main
    framework's parallel pipeline.

    Skipped in subprocess workers (multiprocessing pool children) because the
    docker filter cannot tell sibling workers' containers apart from this
    worker's; killing all of them would clobber concurrent rollouts. The
    parent process is the only place that runs the cleanup.
    """
    if multiprocessing.parent_process() is not None:
        return
    try:
        ls = subprocess.run(
            ["docker", "ps", "-q", "--filter", f"name={_swebench_container_filter()}"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        cids = ls.stdout.strip().splitlines()
        if cids:
            subprocess.run(
                ["docker", "kill", *cids],
                capture_output=True, text=True, timeout=30, check=False,
            )
    except Exception:
        pass


def cleanup_orphan_swebench_containers() -> None:
    """Public alias for the orphan container reaper.

    Safe to call from the parent process at any batch boundary. A no-op when
    nothing is running, when called in a subprocess worker, or when the
    benchmark is non-SWE-Bench (the docker filter matches by container name
    prefix only). This is what baseline launchers and
    :func:`run_episodes_for_prompt` use to mirror ``main.py``'s mid-run
    container hygiene.
    """
    _kill_orphan_swebench_containers()


class SWEBenchAdapter(BenchmarkAdapter):
    name = "swebench"

    # Baseline runners may ask for any of train / val / test / full / eval.
    # Our swebench/data/ already exposes train / val / test / ood_test /
    # ood_val / retry as separate files, so we map abstract pool names onto
    # concrete files. ``eval`` is the legacy alias used by older callers and
    # routes to ``val`` (or ``SWEBENCH_EVAL_POOL`` when set). ``full`` maps
    # to ``test`` because SWEBench has no combined val+test file.
    _DEFAULT_POOL_MAP = {
        "train": "train",
        "val": "val",
        "test": "test",
        "full": "test",
        "eval": "val",
    }

    # Files actually shipped under ``swebench/data/``. Anything matching one of
    # these names is treated as a valid pool name and used verbatim, so callers
    # can also pass concrete names like ``ood_val`` directly.
    _SUPPORTED_POOLS = {
        "train", "test", "val", "val_mini",
        # New SWE-Bench rebalanced pools (val_small15 + val_test35 = original val).
        # Files use bespoke names rather than the ``<pool>_instances.jsonl`` pattern,
        # so the manifest entry must include a ``filename`` field (see env_for_pool).
        "val_small15", "val_test35",
        "full", "ood_test", "ood_val", "retry",
    }

    def __init__(
        self,
        data_dir: Path | None = None,
        train_pool: str | None = None,
        eval_pool: str | None = None,
    ) -> None:
        self.data_dir = data_dir or (AGENT_EVOLVE_ROOT / "environment/tasks/swebench/data")
        self.manifest = self._load_manifest()
        self._pool_map = dict(self._DEFAULT_POOL_MAP)
        # Per-instance overrides win over env vars win over defaults.
        if (env_train := os.getenv("SWEBENCH_TRAIN_POOL", "").strip()):
            self._pool_map["train"] = env_train
        if (env_eval := os.getenv("SWEBENCH_EVAL_POOL", "").strip()):
            self._pool_map["eval"] = env_eval
        if train_pool:
            self._pool_map["train"] = train_pool
        if eval_pool:
            self._pool_map["eval"] = eval_pool
        # Centralised orphan-container cleanup so long baseline runs don't
        # leave SWE-Bench workers idling until the per-container 2h timeout.
        # Skip in subprocess workers; the cleanup itself is a no-op there but
        # registering creates an unnecessary atexit hook.
        if multiprocessing.parent_process() is None:
            atexit.register(_kill_orphan_swebench_containers)

    def _load_manifest(self) -> dict[str, Any]:
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            return {}
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    def _resolve_pool(self, pool: str) -> str:
        """Resolve a baseline pool name to a real swebench data section.

        ``train`` / ``eval`` route through ``_pool_map``; concrete pool names
        like ``ood_val`` pass through unchanged so callers can override via
        ``SWEBENCH_TRAIN_POOL=ood_val`` or by passing ``pool="ood_val"``.
        Unknown names hard-fail to surface typos early instead of silently
        falling back to an unrelated split.
        """
        resolved = self._pool_map.get(pool, pool)
        if resolved not in self._SUPPORTED_POOLS:
            supported = ", ".join(sorted(self._SUPPORTED_POOLS))
            raise ValueError(
                f"SWEBenchAdapter: pool {pool!r} resolved to {resolved!r} "
                f"which is not one of the supported swebench pools: {supported}. "
                f"Override via --swebench-train-pool / --swebench-eval-pool, "
                f"SWEBENCH_TRAIN_POOL / SWEBENCH_EVAL_POOL env vars, or pass a "
                f"concrete pool name."
            )
        return resolved

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        resolved = self._resolve_pool(pool)
        spec = self.manifest.get(resolved, {}) if self.manifest else {}
        # Pool entries may pin a custom filename when the dataset on disk
        # does not follow the conventional ``<pool>_instances.jsonl`` name.
        # Falls back to the convention when ``filename`` is absent.
        filename = spec.get("filename") or f"{resolved}_instances.jsonl"
        overrides: dict[str, str | None] = {
            "SWEBENCH_LOCAL_DATASET": str(self.data_dir),
            "SWEBENCH_DATASET_FILE": str(filename),
            "SWEBENCH_SUBSET": str(spec.get("subset", os.getenv("SWEBENCH_SUBSET", "lite"))),
            "SWEBENCH_SPLIT": str(spec.get("split", os.getenv("SWEBENCH_SPLIT", "test"))),
        }
        # Default to fully offline mode so baselines line up with our
        # ``run_swebench_*`` launchers; respect an explicit caller override.
        if os.getenv("SWEBENCH_OFFLINE") is None:
            overrides["SWEBENCH_OFFLINE"] = "1"
        return overrides

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        return "swebench"

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        # SWEBench has separate val/test data files (not a single test pool to
        # sub-split), so the env's episode_index is already pool-relative.
        return episode_index


class CLWebBenchAdapter(BenchmarkAdapter):
    name = "clwebbench"

    def __init__(
        self,
        *,
        env_name: str = "corpdesk",
        seed: int = 42,
    ):
        self.env_name = env_name
        self.seed = seed
        self._train_ids, self._eval_ids = self._build_split_ids()
        # Sub-split eval pool deterministically into val + test so callers can
        # use val for prompt selection and test for the final reported number.
        # Use a distinct seed (val_seed) so train/eval split doesn't bias
        # which CLWebBench tasks land in val vs test.
        rng = random.Random(self.val_seed)
        shuffled_eval = list(self._eval_ids)
        rng.shuffle(shuffled_eval)
        n_val = int(len(shuffled_eval) * self.val_fraction)
        self._val_ids = shuffled_eval[:n_val]
        self._test_ids = shuffled_eval[n_val:]

    def _build_split_ids(self) -> tuple[list[str], list[str]]:
        root = Path(
            os.getenv(
                "CLWEBBENCH_ROOT",
                str(AGENT_EVOLVE_ROOT / "environment/tasks/clwebbench/CLWebBench"),
            )
        ).expanduser()
        env_path = AGENT_EVOLVE_ROOT / "environment/tasks/clwebbench"
        if str(env_path) not in sys.path:
            sys.path.insert(0, str(env_path))
        from environment.tasks.clwebbench.env import _ensure_clwebbench_on_path

        _ensure_clwebbench_on_path(root)
        from cwb.tasks.registry import TaskRegistry  # type: ignore[import-not-found]

        registry = TaskRegistry()
        tasks = registry.list_by_env(self.env_name)
        task_ids = [task.task_id for task in tasks]
        train_ids = _filter_clwebbench_task_ids(task_ids, env_name=self.env_name, split="train")
        eval_ids = _filter_clwebbench_task_ids(task_ids, env_name=self.env_name, split="test")
        if not train_ids:
            raise RuntimeError(f"No CLWebBench train tasks found for env={self.env_name!r}")
        if not eval_ids:
            raise RuntimeError(
                f"No CLWebBench test tasks found for env={self.env_name!r} "
                "under the legacy split protocol."
            )
        return train_ids, eval_ids

    def _pool_ids(self, pool: str) -> list[str]:
        if pool == "train":
            return self._train_ids
        if pool == "val":
            return self._val_ids
        if pool == "test":
            return self._test_ids
        return self._eval_ids

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        return {
            "CLWEBBENCH_ENV": self.env_name,
            "CLWEBBENCH_TASK_ID": None,
        }

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        ids = self._pool_ids(pool)
        task_id = ids[(episode_index - 1) % len(ids)]
        return f"clwebbench:{task_id}"

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        ids = self._pool_ids(pool)
        return ids[(episode_index - 1) % len(ids)]

    def _effective_episode_index(self, pool: str, episode_index: int) -> int:
        # CLWebBench encodes the val/test split via _val_ids / _test_ids and
        # pins the task_id directly in task_for_episode, so the env-level
        # episode_index is already pool-relative — no shift needed.
        return episode_index

    def run_episode(
        self,
        *,
        pool: str,
        episode_index: int,
        extra_prompt: str,
        max_turns: int,
        skills_dir: Path,
    ) -> EpisodeResult:
        from environment.tasks.clwebbench.direct_eval import run_direct_clwebbench_episode

        task_id = self.task_key_for_episode(pool, episode_index)
        reward_mode = os.getenv("CLWEBBENCH_REWARD_MODE", "binary")
        direct = run_direct_clwebbench_episode(
            task_id=task_id,
            env_name=self.env_name,
            skills_dir=skills_dir,
            extra_prompt=extra_prompt,
            reward_mode=reward_mode,
            clwebbench_root=os.getenv("CLWEBBENCH_ROOT"),
            max_tokens=int(os.getenv("MAX_TOKENS", "8000")),
            max_turns=max_turns,
            save_messages=False,
        )
        step = dict(direct.get("env_step", {}) or {})
        score = float(step.get("reward", 0.0) or 0.0)
        status_line = str(direct.get("status_line", "") or "")
        details = step.get("details")
        evidence = [
            f"task_id={task_id}",
            f"correct={bool(step.get('correct', False))}",
            f"reward={score:.4f}",
            f"details={details}",
        ]
        output_text = str(direct.get("output_text", "") or "")
        submitted_answer = direct.get("submitted_answer")
        observation = direct.get("observation", {})
        trace_summary = (
            f"score={score:.4f}\n"
            f"status={status_line}\n"
            f"evidence={json.dumps(evidence, ensure_ascii=False)}\n"
            "tool_calls=0\n"
            f"final_response={output_text[:1000]}\n"
            f"submitted_answer={json.dumps(submitted_answer, ensure_ascii=False)[:1000]}\n"
            f"observation={json.dumps(observation, ensure_ascii=False)[:1500]}\n"
            "recent_tools:\n(no tool calls; direct JSON evaluation)"
        )

        return EpisodeResult(
            benchmark=self.name,
            pool=pool,
            episode_index=episode_index,
            task_key=task_id,
            task_prompt=str(direct.get("task_prompt", "") or ""),
            score=score,
            status_line=status_line,
            evidence=evidence,
            final_response=output_text,
            trace_summary=trace_summary,
            tool_call_count=0,
            metrics=step,
        )


def make_adapter(name: str, *, cl_env: str, cl_train_size: int, cl_eval_size: int, seed: int) -> BenchmarkAdapter:
    normalized = name.strip().lower().replace("-", "_")
    if normalized == "omni_math":
        return OmniMathAdapter()
    if normalized == "terminal_bench":
        return TerminalBenchAdapter()
    if normalized == "swebench":
        return SWEBenchAdapter()
    if normalized == "clwebbench":
        return CLWebBenchAdapter(
            env_name=cl_env,
            seed=seed,
        )
    if normalized == "ifbench":
        return IFBenchAdapter()
    if normalized == "ifeval":
        return IFEvalAdapter()
    if normalized in {"alpaca_eval", "alpacaeval", "alpaca_eval_1"}:
        return AlpacaEvalAdapter()
    if normalized in {"alpaca_eval_2", "alpacaeval_2", "alpacaeval2", "alpaca_eval2"}:
        return AlpacaEval2Adapter()
    raise ValueError(f"Unsupported benchmark: {name}")


# ---------------------------------------------------------------------------
# Parallel episode helper (SWE-Bench-aware via ProcessPoolExecutor)
# ---------------------------------------------------------------------------
#
# Each baseline (TextGrad / GEPA / EvoPrompt / Reflexion / Fewshots) used to
# call ``adapter.run_episode`` in a tight ``for`` loop. SWE-Bench rollouts
# take 5–20 minutes each, so 100+ episodes serialise to many hours. Workers
# are safe to run in parallel processes because:
#
#   * SWEBenchEnvironment is a process-level singleton (registry cache); each
#     subprocess imports it fresh and gets its own _LAST_SUBMISSIONS /
#     _eval_cache / DockerSession / container.
#   * Container names embed a random uuid so cross-process collisions are nil.
#   * temporary_environ() flips ``SWEBENCH_DATASET_FILE`` per call, but each
#     subprocess has its own ``os.environ`` so siblings don't fight.
#
# The helper also bakes in a per-(prompt, episode) JSON cache. Re-running the
# same baseline with the same ``cache_dir`` therefore skips already-completed
# episodes — that's the primary baseline-level resume mechanism.


def _run_episode_in_worker(
    benchmark: str,
    pool: str,
    episode_index: int,
    extra_prompt: str,
    max_turns: int,
    skills_dir: str,
    cl_env: str,
    cl_train_size: int,
    cl_eval_size: int,
    seed: int,
) -> EpisodeResult:
    adapter = make_adapter(
        benchmark,
        cl_env=cl_env,
        cl_train_size=cl_train_size,
        cl_eval_size=cl_eval_size,
        seed=seed,
    )
    return adapter.run_episode(
        pool=pool,
        episode_index=episode_index,
        extra_prompt=extra_prompt,
        max_turns=max_turns,
        skills_dir=Path(skills_dir),
    )


def _make_error_episode(
    *,
    benchmark: str,
    pool: str,
    episode_index: int,
    extra_prompt: str,
    error: Exception,
) -> EpisodeResult:
    """Build a stub EpisodeResult for a failed rollout.

    Used when a worker throws (e.g. transient LLM/Docker error) so the rest
    of the batch can finish. The stub is *not* written to the cache, so a
    subsequent re-run will retry the failed episode.
    """
    msg = str(error)[:600]
    return EpisodeResult(
        benchmark=benchmark,
        pool=pool,
        episode_index=episode_index,
        task_key=f"{benchmark}:{pool}:{episode_index}",
        task_prompt="",
        score=0.0,
        status_line=f"FAILED: {type(error).__name__}: {msg[:200]}",
        evidence=[f"error_type={type(error).__name__}"],
        final_response="",
        trace_summary=f"WORKER_FAILURE: {msg}",
        tool_call_count=0,
        metrics={"_error": True, "_error_type": type(error).__name__, "_error_msg": msg},
    )


def run_episodes_for_prompt(
    *,
    benchmark: str,
    pool: str,
    episode_indices: Iterable[int],
    extra_prompt: str,
    max_turns: int,
    skills_dir: Path,
    max_workers: int = 1,
    cache_dir: Path | None = None,
    cl_env: str = "shopping",
    cl_train_size: int = 50,
    cl_eval_size: int = 20,
    seed: int = 42,
    on_result: Any = None,
    adapter: BenchmarkAdapter | None = None,
) -> list[EpisodeResult]:
    """Run *episode_indices* against *extra_prompt*, with cache + optional pool.

    * ``max_workers <= 1`` keeps the call inline in the current process; this
      preserves the original sequential semantics for non-SWE-Bench baselines
      so the change does **not** affect Omni-MATH / Terminal-Bench / CLWebBench.
    * ``cache_dir`` enables resume: each (pool, ep, prompt+max_turns) is
      cached to disk so re-running picks up where the last run stopped.
    * ``on_result(EpisodeResult)`` is called as soon as each episode resolves
      (cache hit or worker return) — useful for live logging.
    * ``adapter`` is reused for the inline path; ignored for the pool path.
    """
    indices = list(episode_indices)
    if not indices:
        return []

    cached: dict[int, EpisodeResult] = {}
    todo: list[int] = []
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for ep in indices:
            cp = _episode_cache_path(
                cache_dir,
                benchmark=benchmark,
                pool=pool,
                episode_index=ep,
                extra_prompt=extra_prompt,
                max_turns=max_turns,
            )
            hit = _load_cached_episode(cp)
            if hit is not None:
                cached[ep] = hit
                if on_result is not None:
                    on_result(hit)
            else:
                todo.append(ep)
    else:
        todo = list(indices)

    fresh: dict[int, EpisodeResult] = {}
    if todo:
        if max_workers <= 1:
            local_adapter = adapter or make_adapter(
                benchmark,
                cl_env=cl_env,
                cl_train_size=cl_train_size,
                cl_eval_size=cl_eval_size,
                seed=seed,
            )
            for ep in todo:
                cache_this = True
                try:
                    result = local_adapter.run_episode(
                        pool=pool,
                        episode_index=ep,
                        extra_prompt=extra_prompt,
                        max_turns=max_turns,
                        skills_dir=skills_dir,
                    )
                except Exception as exc:
                    # One bad rollout (transient LLM/Docker error) should
                    # not abort the rest of the batch. Record a stub so the
                    # caller can compute a partial mean; do NOT cache it so
                    # a re-run will retry the failed episode.
                    result = _make_error_episode(
                        benchmark=benchmark, pool=pool, episode_index=ep,
                        extra_prompt=extra_prompt, error=exc,
                    )
                    cache_this = False
                if cache_this and cache_dir is not None:
                    _save_cached_episode(
                        _episode_cache_path(
                            cache_dir,
                            benchmark=benchmark,
                            pool=pool,
                            episode_index=ep,
                            extra_prompt=extra_prompt,
                            max_turns=max_turns,
                        ),
                        result,
                    )
                fresh[ep] = result
                if on_result is not None:
                    on_result(result)
        else:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max_workers, mp_context=ctx
            ) as executor:
                future_to_ep = {
                    executor.submit(
                        _run_episode_in_worker,
                        benchmark,
                        pool,
                        ep,
                        extra_prompt,
                        max_turns,
                        str(skills_dir),
                        cl_env,
                        cl_train_size,
                        cl_eval_size,
                        seed,
                    ): ep
                    for ep in todo
                }
                for fut in concurrent.futures.as_completed(future_to_ep):
                    ep = future_to_ep[fut]
                    cache_this = True
                    try:
                        result = fut.result()
                    except Exception as exc:
                        # Worker subprocess crash (transient API/Docker error,
                        # OOM, segfault, etc.). Same handling as the inline
                        # path: stub result with score=0.0, no cache write,
                        # so a re-run picks up the failed episode.
                        result = _make_error_episode(
                            benchmark=benchmark, pool=pool, episode_index=ep,
                            extra_prompt=extra_prompt, error=exc,
                        )
                        cache_this = False
                    if cache_this and cache_dir is not None:
                        _save_cached_episode(
                            _episode_cache_path(
                                cache_dir,
                                benchmark=benchmark,
                                pool=pool,
                                episode_index=ep,
                                extra_prompt=extra_prompt,
                                max_turns=max_turns,
                            ),
                            result,
                        )
                    fresh[ep] = result
                    if on_result is not None:
                        on_result(result)
            # All workers have exited (executor.__exit__ joined them). Any
            # ``agent-evolve-swebench-*`` container still alive at this point
            # belongs to a worker that crashed before its own DockerSession
            # cleanup ran, so killing it now is safe and prevents the orphan
            # from holding memory until SWEBENCH_CONTAINER_TIMEOUT (default
            # 2h). Mirrors ``main._cleanup_orphan_containers`` invoked
            # between parallel batches in the main framework. No-op for
            # non-SWE-Bench benchmarks (the docker filter matches nothing).
            cleanup_orphan_swebench_containers()

    combined = {**cached, **fresh}
    return [combined[ep] for ep in indices if ep in combined]
