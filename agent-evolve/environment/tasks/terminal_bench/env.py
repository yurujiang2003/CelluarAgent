"""Terminal-Bench task environment adapter.

Each ``reset()`` spins up a per-task ``docker compose`` stack, copies
``run-tests.sh`` + ``tests/`` into the client container at ``/tests/``, and
exposes ``step(command=...)`` for agent exploration. ``step(command="submit")``
runs ``bash /tests/run-tests.sh`` and parses pytest output into a reward.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import re
import weakref
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment
from .docker_utils import (
    CLIENT_CWD,
    CONTAINER_TEST_DIR,
    ComposeSession,
)

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = MODULE_DIR / "data"

# Per-step output cap. Unbounded outputs (`apt-get install`, `cat /huge/file`,
# training-loop logs) accumulate across ~100 turns and saturate the LLM
# provider's input limit (OpenRouter GLM: 8 MB). Keep head + tail so the
# agent still sees how a command started and how it ended.
#
# Override via env var ``TB_STEP_MAX_HEAD`` / ``TB_STEP_MAX_TAIL`` if needed.
_STEP_MAX_HEAD = int(os.getenv("TB_STEP_MAX_HEAD", "2000"))
_STEP_MAX_TAIL = int(os.getenv("TB_STEP_MAX_TAIL", "6000"))


def _truncate_step_output(raw: str) -> str:
    """head + [truncated N chars] + tail, if raw exceeds head+tail limit."""
    if not raw:
        return raw
    limit = _STEP_MAX_HEAD + _STEP_MAX_TAIL
    if len(raw) <= limit:
        return raw
    dropped = len(raw) - limit
    return (
        raw[:_STEP_MAX_HEAD]
        + f"\n...[truncated {dropped} chars — env_step output capped at {limit} chars]...\n"
        + raw[-_STEP_MAX_TAIL:]
    )

# ANSI escape sequences from pytest's colored output — strip before regex.
_ANSI = re.compile(r"\x1b\[[0-9;]*[mK]")

# pytest summary line: e.g. ``===== 3 passed in 0.12s =====``
_PYTEST_SUMMARY = re.compile(
    r"=+\s*((?:\d+\s+(?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected)[,\s]*)+)"
    r"(?:in\s+[\d.]+\s*s)?\s*=+",
)
_COUNT_PATTERN = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped|xfailed|xpassed)")

# Module-level store so runtime.py can access the last submit result
# (trace.result_preview is truncated to 500 chars).
_LAST_SUBMISSIONS: dict[str, dict[str, Any]] = {}

# Cache key is (split, data_dir) so that flipping either TB_SPLIT or
# TB_LOCAL_DATASET in a single process does not yield stale rows.
_dataset_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

_VALID_SPLITS = ("train", "test")

# One module-level atexit handler over a weak set of envs; avoids accumulating
# per-instance callbacks in atexit's registry across many env constructions.
_LIVE_ENVS: "weakref.WeakSet[TerminalBenchEnvironment]" = weakref.WeakSet()


def _cleanup_all_envs() -> None:
    for env in list(_LIVE_ENVS):
        try:
            env.cleanup()
        except Exception as exc:
            logger.debug("atexit cleanup failed: %s", exc)


atexit.register(_cleanup_all_envs)


def _resolve_data_dir() -> Path:
    override = os.getenv("TB_LOCAL_DATASET", "").strip()
    return Path(override) if override else DEFAULT_DATA_DIR


def _load_dataset() -> list[dict[str, Any]]:
    """Load the active split (TB_SPLIT env var, default 'train').

    Cache is keyed by split so a single process can, in principle, flip splits
    without re-reading — but in practice one run pins one split via its env.
    """
    split = os.getenv("TB_SPLIT", "train").strip().lower()
    if split not in _VALID_SPLITS:
        raise ValueError(
            f"TB_SPLIT must be one of {_VALID_SPLITS}, got {split!r}"
        )
    data_dir = _resolve_data_dir()
    cache_key = (split, str(data_dir))
    if cache_key in _dataset_cache:
        return _dataset_cache[cache_key]

    jsonl = data_dir / f"{split}_instances.jsonl"
    if not jsonl.exists():
        raise FileNotFoundError(
            f"Local terminal-bench dataset missing at {jsonl}. "
            "Run: python agent-evolve/environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py"
        )

    rows: list[dict[str, Any]] = []
    with jsonl.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    logger.info(
        "Loaded %d terminal-bench instances (split=%s) from %s",
        len(rows), split, jsonl,
    )
    _dataset_cache[cache_key] = rows
    return rows


def _resolve_task_dir(instance: dict[str, Any]) -> Path:
    raw = instance.get("task_dir", "")
    if not raw:
        raise ValueError(f"instance missing task_dir: {instance.get('task_id')}")
    p = Path(raw)
    return p if p.is_absolute() else (MODULE_DIR / p)


def _parse_pytest_output(output: str) -> dict[str, int]:
    """Parse pytest summary counts from combined stdout/stderr.

    Uses the *last* summary line (most recent / outermost run) when multiple
    are present — matches pytest's own exit-code semantics and avoids being
    fooled by nested runs that print their own summary.
    """
    clean = _ANSI.sub("", output or "")
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0,
              "xfailed": 0, "xpassed": 0}

    matches = _PYTEST_SUMMARY.findall(clean)
    if matches:
        region = matches[-1]
    else:
        region = clean

    for n, kind in _COUNT_PATTERN.findall(region):
        n_int = int(n)
        if kind == "passed":
            counts["passed"] = max(counts["passed"], n_int)
        elif kind == "failed":
            counts["failed"] = max(counts["failed"], n_int)
        elif kind in ("error", "errors"):
            counts["errors"] = max(counts["errors"], n_int)
        elif kind == "skipped":
            counts["skipped"] = max(counts["skipped"], n_int)
        elif kind == "xfailed":
            counts["xfailed"] = max(counts["xfailed"], n_int)
        elif kind == "xpassed":
            counts["xpassed"] = max(counts["xpassed"], n_int)

    counts["total"] = (counts["passed"] + counts["failed"] + counts["errors"]
                       + counts["skipped"] + counts["xfailed"] + counts["xpassed"])
    # Explicit zero-test signal so downstream can distinguish "tests ran but
    # all passed" (reward=1.0) from "pytest ran but collected nothing".
    counts["no_tests_ran"] = int(counts["total"] == 0)
    return counts


class TerminalBenchEnvironment(TaskEnvironment):
    """One-task-at-a-time terminal-bench environment backed by docker compose."""

    def __init__(self) -> None:
        self._instances: list[dict[str, Any]] = []
        self._instance: dict[str, Any] | None = None
        self._idx: int = 0
        self._session: ComposeSession | None = None
        self._submitted: bool = False
        self._episode: int = 0
        # Module-level atexit (_cleanup_all_envs above) iterates this weak set
        # at process exit, so no-submit paths still tear down their compose
        # stacks without extending per-instance lifetime or leaking callback
        # slots if many envs are constructed.
        _LIVE_ENVS.add(self)

    # ------------------------------------------------------------------
    # Dataset helpers
    # ------------------------------------------------------------------

    def _find_instance(
        self,
        *,
        task_id: str | None,
        index: int | None,
    ) -> tuple[dict[str, Any], int]:
        instances = _load_dataset()
        self._instances = instances
        if not instances:
            raise RuntimeError("No terminal-bench instances available — empty dataset.")

        if task_id is not None:
            for i, inst in enumerate(instances):
                if inst.get("task_id") == task_id:
                    return inst, i
            sample = [inst.get("task_id") for inst in instances[:5]]
            raise ValueError(f"task_id {task_id!r} not found. First 5: {sample}")
        idx = index if index is not None else 0
        if idx < 0 or idx >= len(instances):
            raise IndexError(f"index {idx} out of range ({len(instances)} instances)")
        return instances[idx], idx

    # ------------------------------------------------------------------
    # TaskEnvironment interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        task_id: str | None = None,
        index: int | None = None,
        subset: str = "core-v0.1.1",
        timeout: int | None = None,
        build_timeout: int | None = None,
        test_timeout: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.cleanup()

        timeout = timeout or int(os.getenv("TB_TIMEOUT", "60"))
        build_timeout = build_timeout or int(os.getenv("TB_BUILD_TIMEOUT", "600"))

        instance, idx = self._find_instance(task_id=task_id, index=index)
        self._instance = instance
        self._idx = idx
        self._submitted = False
        self._episode += 1

        if test_timeout is None:
            test_timeout = int(instance.get("max_test_timeout_sec", 180.0))

        artifacts_dir = MODULE_DIR / "artifacts"
        self._session = ComposeSession(
            task_id=instance["task_id"],
            task_dir=_resolve_task_dir(instance),
            host_artifacts_dir=artifacts_dir,
            episode=self._episode,
            timeout=timeout,
            build_timeout=build_timeout,
            test_timeout=test_timeout,
        )
        self._session.start()

        obs = self._observe_dict()
        obs["subset"] = subset
        return obs

    def observe(self) -> dict[str, Any]:
        if self._instance is None:
            raise RuntimeError("Environment not initialized. Call env_reset() first.")
        return self._observe_dict()

    def step(self, *, command: str) -> dict[str, Any]:
        if self._session is None or self._instance is None:
            raise RuntimeError("Environment not initialized. Call env_reset() first.")
        if self._submitted:
            raise RuntimeError("Episode already submitted. Call env_reset() for a new task.")

        if command.strip().lower() == "submit":
            return self._submit()

        result = self._session.exec_command(command)
        return {
            "task": "terminal_bench",
            "task_id": self._instance.get("task_id", ""),
            "output": _truncate_step_output(result.get("output", "") or ""),
            "returncode": result.get("returncode", -1),
            "done": False,
        }

    def next_sample(self) -> dict[str, Any]:
        self._idx += 1
        if self._idx >= len(self._instances):
            raise IndexError("No more terminal-bench tasks. Re-prepare dataset for more.")
        inst = self._instances[self._idx]
        return self.reset(task_id=inst["task_id"])

    def cleanup(self) -> None:
        if self._session is not None:
            self._session.cleanup()
            self._session = None

    def __del__(self) -> None:
        try:
            self.cleanup()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def _submit(self) -> dict[str, Any]:
        assert self._session is not None and self._instance is not None
        task_id = self._instance.get("task_id", "")
        result = self._session.run_tests()
        output = result.get("output", "") or ""
        returncode = int(result.get("returncode", -1))

        counts = _parse_pytest_output(output)
        # Reward semantics (matches pytest's exit-code convention):
        #   - returncode==0 required (no test failure, no collection error)
        #   - no failed / errors / xpassed (xpassed = expected-failure that
        #     unexpectedly PASSED → should fail the suite per pytest defaults)
        #   - at least one real passing signal (passed or xfailed). This allows
        #     an xfail-only suite to score 1.0, matching pytest rc=0.
        reward = (
            1.0
            if (
                counts["failed"] == 0
                and counts["errors"] == 0
                and counts["xpassed"] == 0
                and (counts["passed"] >= 1 or counts["xfailed"] >= 1)
                and returncode == 0
            )
            else 0.0
        )

        tail = output[-2000:] if len(output) > 2000 else output
        payload = {
            "task": "terminal_bench",
            "task_id": task_id,
            "output": tail,
            "returncode": returncode,
            "done": True,
            "reward": reward,
            "test_results": counts,
        }
        if "error" in result:
            payload["error"] = result["error"]

        _LAST_SUBMISSIONS[task_id] = {
            "reward": reward,
            "returncode": returncode,
            "test_results": counts,
            "output_tail": tail,
            "episode": self._episode,
        }

        self._submitted = True
        self._persist_artifact(task_id, output, counts, reward)
        self.cleanup()
        return payload

    def _persist_artifact(
        self,
        task_id: str,
        output: str,
        counts: dict[str, int],
        reward: float,
    ) -> None:
        # Key on the ComposeSession prefix (carries per-episode UUID) rather
        # than episode-index alone, so concurrent runs can't clobber each other.
        session_key = self._session.prefix if self._session else f"ep-{self._episode}"
        try:
            out_dir = MODULE_DIR / "artifacts" / task_id / session_key
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "pytest.log").write_text(output)
            (out_dir / "result.json").write_text(
                json.dumps(
                    {"task_id": task_id, "episode": self._episode,
                     "session": session_key, "reward": reward, **counts},
                    indent=2,
                )
            )
        except Exception as exc:
            logger.debug("persist_artifact failed for %s: %s", task_id, exc)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _observe_dict(self) -> dict[str, Any]:
        inst = self._instance or {}
        return {
            "task": "terminal_bench",
            "task_id": inst.get("task_id", ""),
            "instruction": inst.get("instruction", ""),
            "difficulty": inst.get("difficulty", ""),
            "tags": list(inst.get("tags") or []),
            "parser_name": inst.get("parser_name", "pytest"),
            "run_tests_in_same_shell": bool(inst.get("run_tests_in_same_shell", False)),
            "max_agent_timeout_sec": float(inst.get("max_agent_timeout_sec", 900.0)),
            "max_test_timeout_sec": float(inst.get("max_test_timeout_sec", 180.0)),
            "services": list(inst.get("services") or ["client"]),
            "client_service": "client",
            "cwd": CLIENT_CWD,
            "test_dir": CONTAINER_TEST_DIR,
            "version": "terminal-bench-core-v0.1.1",
        }
