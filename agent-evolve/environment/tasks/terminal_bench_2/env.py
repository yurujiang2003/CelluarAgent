"""Terminal-Bench 2.0 task environment adapter.

Each ``reset()`` pulls (if needed) the prebuilt task image, starts a per-task
``docker run -d ... sleep infinity`` container, copies ``tests/`` into
``/tests/`` via ``docker cp``, and exposes ``step(command=...)`` for agent
exploration. ``step(command="submit")`` runs ``bash /tests/test.sh`` and reads
``/logs/verifier/reward.txt`` ('0' or '1') into a reward.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import weakref
from pathlib import Path
from typing import Any

_OWNER_PID = os.getpid()

from ..base import TaskEnvironment
from .docker_utils import (
    CLIENT_CWD,
    CONTAINER_TEST_DIR,
    DockerSession,
)

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = MODULE_DIR / "data"

# Per-step output cap (mirrors TB-1; see env.py comment there for rationale).
_STEP_MAX_HEAD = int(os.getenv("TB2_STEP_MAX_HEAD", "2000"))
_STEP_MAX_TAIL = int(os.getenv("TB2_STEP_MAX_TAIL", "6000"))


def _truncate_step_output(raw: str) -> str:
    if not raw:
        return raw
    limit = _STEP_MAX_HEAD + _STEP_MAX_TAIL
    if len(raw) <= limit:
        return raw
    dropped = len(raw) - limit
    return (
        raw[:_STEP_MAX_HEAD]
        + f"\n...[truncated {dropped} chars - env_step output capped at {limit} chars]...\n"
        + raw[-_STEP_MAX_TAIL:]
    )

# Module-level store so runtime.py can access the last submit result
# (trace.result_preview is truncated to 500 chars).
_LAST_SUBMISSIONS: dict[str, dict[str, Any]] = {}

# Cache key is (split, data_dir) so flipping either TB2_SPLIT or
# TB2_LOCAL_DATASET in a single process does not yield stale rows.
_dataset_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

_VALID_SPLITS = ("train", "test", "full")

# One module-level atexit handler over a weak set of envs.
_LIVE_ENVS: "weakref.WeakSet[TerminalBench2Environment]" = weakref.WeakSet()


def _cleanup_all_envs() -> None:
    # Only the process that originally registered envs may tear them down.
    # After fork(), the child inherits _LIVE_ENVS but the containers are owned
    # by the parent — running cleanup there would `docker rm -f` live work.
    if os.getpid() != _OWNER_PID:
        return
    for env in list(_LIVE_ENVS):
        try:
            env.cleanup()
        except Exception as exc:
            logger.debug("atexit cleanup failed: %s", exc)


def _clear_envs_in_child() -> None:
    """Drop the parent's env weakrefs after fork so the child can't cleanup them."""
    _LIVE_ENVS.clear()


atexit.register(_cleanup_all_envs)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_clear_envs_in_child)


def _resolve_data_dir() -> Path:
    override = os.getenv("TB2_LOCAL_DATASET", "").strip()
    return Path(override) if override else DEFAULT_DATA_DIR


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_dataset() -> list[dict[str, Any]]:
    """Load the active split (TB2_SPLIT env var, default 'train').

    ``full`` reads both train and test for cross-pool eval. Cache is keyed by
    (split, data_dir).
    """
    split = os.getenv("TB2_SPLIT", "train").strip().lower()
    if split not in _VALID_SPLITS:
        raise ValueError(
            f"TB2_SPLIT must be one of {_VALID_SPLITS}, got {split!r}"
        )
    data_dir = _resolve_data_dir()
    cache_key = (split, str(data_dir))
    if cache_key in _dataset_cache:
        return _dataset_cache[cache_key]

    if split == "full":
        files = [data_dir / "train_instances.jsonl", data_dir / "test_instances.jsonl"]
    else:
        files = [data_dir / f"{split}_instances.jsonl"]

    rows: list[dict[str, Any]] = []
    for jsonl in files:
        if not jsonl.exists():
            raise FileNotFoundError(
                f"Local terminal-bench-2 dataset missing at {jsonl}. "
                "Run the prepare script first."
            )
        rows.extend(_read_jsonl(jsonl))

    logger.info(
        "Loaded %d terminal-bench-2 instances (split=%s) from %s",
        len(rows), split, data_dir,
    )
    _dataset_cache[cache_key] = rows
    return rows


def _resolve_task_dir(instance: dict[str, Any]) -> Path:
    raw = instance.get("task_dir", "")
    if not raw:
        raise ValueError(f"instance missing task_dir: {instance.get('task_id')}")
    p = Path(raw)
    return p if p.is_absolute() else (MODULE_DIR / p)


class TerminalBench2Environment(TaskEnvironment):
    """One-task-at-a-time terminal-bench-2 environment backed by ``docker run``."""

    def __init__(self) -> None:
        self._instances: list[dict[str, Any]] = []
        self._instance: dict[str, Any] | None = None
        self._idx: int = 0
        self._session: DockerSession | None = None
        self._submitted: bool = False
        self._episode: int = 0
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
            raise RuntimeError("No terminal-bench-2 instances available — empty dataset.")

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
        subset: str = "tb2-2025-10-31",
        timeout: int | None = None,
        pull_timeout: int | None = None,
        test_timeout: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.cleanup()

        timeout = timeout or int(os.getenv("TB2_TIMEOUT", "60"))
        pull_timeout = pull_timeout or int(os.getenv("TB2_PULL_TIMEOUT", "900"))

        instance, idx = self._find_instance(task_id=task_id, index=index)
        self._instance = instance
        self._idx = idx
        self._submitted = False
        self._episode += 1

        if test_timeout is None:
            test_timeout = int(instance.get("verifier_timeout_sec", 900.0))

        docker_image = instance.get("docker_image", "")
        if not docker_image:
            raise ValueError(
                f"instance {instance.get('task_id')!r} missing docker_image"
            )

        artifacts_dir = MODULE_DIR / "artifacts"
        session = DockerSession(
            task_id=instance["task_id"],
            task_dir=_resolve_task_dir(instance),
            docker_image=docker_image,
            host_artifacts_dir=artifacts_dir,
            episode=self._episode,
            cpus=instance.get("cpus", 1),
            memory=str(instance.get("memory", "2G")),
            storage=str(instance.get("storage", "10G")),
            timeout=timeout,
            pull_timeout=pull_timeout,
            test_timeout=test_timeout,
        )
        try:
            session.start()
        except Exception:
            self._instance = None
            raise
        self._session = session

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
            "task": "terminal_bench_2",
            "task_id": self._instance.get("task_id", ""),
            "output": _truncate_step_output(result.get("output", "") or ""),
            "returncode": result.get("returncode", -1),
            "done": False,
        }

    def next_sample(self) -> dict[str, Any]:
        self._idx += 1
        if self._idx >= len(self._instances):
            raise IndexError("No more terminal-bench-2 tasks. Re-prepare dataset for more.")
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
        # Mark submitted FIRST so a mid-flight raise still bars further steps.
        self._submitted = True
        try:
            result = self._session.run_tests()
            output = result.get("output", "") or ""
            returncode = int(result.get("returncode", -1))
            reward = float(result.get("reward", 0.0))
            reward_raw = str(result.get("reward_raw", ""))

            test_results = {
                "reward_raw": reward_raw,
                "reward": reward,
                "returncode": returncode,
            }

            tail = output[-2000:] if len(output) > 2000 else output
            payload: dict[str, Any] = {
                "task": "terminal_bench_2",
                "task_id": task_id,
                "output": tail,
                "returncode": returncode,
                "done": True,
                "reward": reward,
                "test_results": test_results,
            }
            if "error" in result:
                payload["error"] = result["error"]

            _LAST_SUBMISSIONS[task_id] = {
                "reward": reward,
                "returncode": returncode,
                "test_results": test_results,
                "output_tail": tail,
                "episode": self._episode,
                "session": self._session.prefix if self._session else "",
            }

            self._persist_artifact(task_id, output, test_results, reward)
            return payload
        finally:
            self.cleanup()

    def _persist_artifact(
        self,
        task_id: str,
        output: str,
        test_results: dict[str, Any],
        reward: float,
    ) -> None:
        # Key on the DockerSession prefix (carries per-episode UUID) rather
        # than episode-index alone, so concurrent runs can't clobber each other.
        session_key = self._session.prefix if self._session else f"ep-{self._episode}"
        try:
            out_dir = MODULE_DIR / "artifacts" / task_id / session_key
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "pytest.log").write_text(output)
            (out_dir / "result.json").write_text(
                json.dumps(
                    {
                        "task_id": task_id,
                        "episode": self._episode,
                        "session": session_key,
                        "reward": reward,
                        **test_results,
                    },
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
            "task": "terminal_bench_2",
            "task_id": inst.get("task_id", ""),
            "instruction": inst.get("instruction", ""),
            "difficulty": inst.get("difficulty", ""),
            "category": inst.get("category", ""),
            "tags": list(inst.get("tags") or []),
            "docker_image": inst.get("docker_image", ""),
            "cpus": inst.get("cpus", 1),
            "memory": inst.get("memory", "2G"),
            "storage": inst.get("storage", "10G"),
            "agent_timeout_sec": float(inst.get("agent_timeout_sec", 900.0)),
            "verifier_timeout_sec": float(inst.get("verifier_timeout_sec", 900.0)),
            "build_timeout_sec": float(inst.get("build_timeout_sec", 600.0)),
            "client_service": "client",
            "cwd": CLIENT_CWD,
            "test_dir": CONTAINER_TEST_DIR,
            "version": "tb2-2025-10-31",
        }
