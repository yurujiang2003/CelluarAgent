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
    name: str = ""

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        raise NotImplementedError

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        raise NotImplementedError

    def task_key_for_episode(self, pool: str, episode_index: int) -> str:
        return self.task_for_episode(pool, episode_index)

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

            task_prompt = runtime_handler.build_episode_task(episode_index)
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

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        split = "train" if pool in {"train", "val"} else "test"
        return {"OMNI_MATH_SPLIT": split}

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        split = "train" if pool in {"train", "val"} else "test"
        return f"omni_math:{split}"


class TerminalBenchAdapter(BenchmarkAdapter):
    name = "terminal_bench"

    def env_for_pool(self, pool: str) -> dict[str, str | None]:
        if pool in {"train", "val"}:
            return {"TB_SPLIT": "train"}
        return {"TB2_SPLIT": "test"}

    def task_for_episode(self, pool: str, episode_index: int) -> str:
        return "terminal_bench" if pool in {"train", "val"} else "terminal_bench_2"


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

    # The four baseline runners only ever ask for pool ∈ {"train", "eval"}, but
    # our swebench/data/ exposes train / test / val / ood_test / ood_val /
    # retry. Map the abstract baseline pool onto a real data file.  The
    # in-distribution validation pool (``val``) is the most informative
    # default for ``eval`` because it shares the train sampling pool but is
    # disjoint from train.
    _DEFAULT_POOL_MAP = {"train": "train", "eval": "val"}

    # Files actually shipped under ``swebench/data/``. Anything matching one of
    # these names is treated as a valid pool name and used verbatim, so callers
    # can also pass concrete names like ``ood_val`` directly.
    _SUPPORTED_POOLS = {"train", "test", "val", "ood_test", "ood_val", "retry"}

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

    def _build_split_ids(self) -> tuple[list[str], list[str]]:
        root = Path(os.getenv("CLWEBBENCH_ROOT", "/Users/yurujiang/Desktop/CLWebBench")).expanduser()
        env_path = AGENT_EVOLVE_ROOT / "environment/tasks/CLWebBench"
        if str(env_path) not in sys.path:
            sys.path.insert(0, str(env_path))
        from environment.tasks.CLWebBench.env import _ensure_clwebbench_on_path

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
        return self._train_ids if pool in {"train", "val"} else self._eval_ids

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
