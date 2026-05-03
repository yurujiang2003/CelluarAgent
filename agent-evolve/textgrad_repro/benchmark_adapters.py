from __future__ import annotations

import atexit
import json
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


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


@contextmanager
def temporary_environ(overrides: dict[str, str | None]) -> Iterator[None]:
    old: dict[str, str | None] = {}
    for key, value in overrides.items():
        old[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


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


class TerminalBenchAdapter(BenchmarkAdapter):
    name = "terminal_bench"

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        if pool in {"train", "val"}:
            return {"TB_SPLIT": "train"}
        return {"TB2_SPLIT": "test"}

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        return "terminal_bench" if pool in {"train", "val"} else "terminal_bench_2"

    def _full_test_size(self) -> int:
        if not hasattr(self, "_cached_test_size"):
            # Eval pool is TB-2's test split (cross-distribution layout).
            path = AGENT_EVOLVE_ROOT / "environment/tasks/terminal_bench_2/data/test_instances.jsonl"
            try:
                with open(path, encoding="utf-8") as f:
                    self._cached_test_size = sum(1 for ln in f if ln.strip())
            except Exception:
                self._cached_test_size = 0
        return self._cached_test_size


_SWEBENCH_CONTAINER_NAME_PREFIX = "agent-evolve-swebench"


def _kill_orphan_swebench_containers() -> None:
    """Best-effort: kill any leftover ``agent-evolve-swebench-*`` containers.

    Mirrors ``main._cleanup_orphan_containers`` but lives here so the baseline
    runners stay independent of ``main.py``. Runs on interpreter shutdown so
    long Reflexion / EvoPrompt / GEPA runs don't leak Docker workers (which
    otherwise idle until ``SWEBENCH_CONTAINER_TIMEOUT``, default 2h).
    """
    try:
        ls = subprocess.run(
            ["docker", "ps", "-q", "--filter", f"name={_SWEBENCH_CONTAINER_NAME_PREFIX}"],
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


class SWEBenchAdapter(BenchmarkAdapter):
    name = "swebench"

    # Baseline runners may ask for any of train / val / test / full / eval.
    # Our swebench/data/ already exposes train / val / test / ood_test /
    # ood_val / retry as separate files, so we map abstract pool names onto
    # concrete files. ``eval`` is the legacy alias used by older callers and
    # routes to ``val`` (the in-distribution validation file). ``full`` maps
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
    _SUPPORTED_POOLS = {"train", "test", "val", "full", "ood_test", "ood_val", "retry"}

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
        overrides: dict[str, str | None] = {
            "SWEBENCH_LOCAL_DATASET": str(self.data_dir),
            "SWEBENCH_DATASET_FILE": f"{resolved}_instances.jsonl",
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
    raise ValueError(f"Unsupported benchmark: {name}")
