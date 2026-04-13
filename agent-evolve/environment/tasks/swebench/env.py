"""SWE-Bench task environment adapter.

Each ``reset()`` starts a fresh Docker container from the SWE-Bench eval
image for the selected instance.  The agent interacts by running bash
commands via ``step(command=...)``.  Calling ``step(command="submit")``
extracts the ``git diff`` patch, cleans up the container, and marks the
episode as done.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment
from .docker_utils import (
    DATASET_MAPPING,
    DockerSession,
    get_swebench_docker_image_name,
    prune_swebench_docker_images,
)

logger = logging.getLogger(__name__)

# Module-level store so the runtime evaluator can access the full patch
# (the trace's result_preview is truncated to 500 chars).
_LAST_SUBMISSIONS: dict[str, str] = {}

_local_dataset_cache: dict[str, list[dict[str, Any]]] = {}


def _load_local_jsonl(local_dir: str) -> list[dict[str, Any]]:
    """Load instances from a local JSONL file.

    The filename is controlled by ``SWEBENCH_DATASET_FILE`` (default
    ``train_instances.jsonl``).  Set to ``test_instances.jsonl`` for
    eval-only runs.  Results are cached per filename.
    """
    filename = os.getenv("SWEBENCH_DATASET_FILE", "train_instances.jsonl")
    if filename in _local_dataset_cache:
        return _local_dataset_cache[filename]

    jsonl_path = Path(local_dir) / filename
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Local dataset not found at {jsonl_path}. "
            "Run environment/tasks/swebench/scripts/prepare_swebench_dataset.py first, "
            "or check SWEBENCH_DATASET_FILE / SWEBENCH_LOCAL_DATASET."
        )
    instances: list[dict[str, Any]] = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                instances.append(json.loads(line))
    logger.info("Loaded %d instances from %s", len(instances), jsonl_path)
    _local_dataset_cache[filename] = instances
    return instances


class SWEBenchEnvironment(TaskEnvironment):
    """One-instance-at-a-time SWE-Bench environment backed by Docker."""

    def __init__(self) -> None:
        self._dataset_cache: dict[str, list[dict]] = {}
        self._session: DockerSession | None = None
        self._instance: dict[str, Any] | None = None
        self._instances: list[dict[str, Any]] = []
        self._idx: int = 0
        self._submitted: bool = False

    # ------------------------------------------------------------------
    # Dataset helpers
    # ------------------------------------------------------------------

    def _load_dataset(self, subset: str, split: str) -> list[dict[str, Any]]:
        cache_key = f"{subset}::{split}"
        if cache_key not in self._dataset_cache:
            local_dir = os.getenv("SWEBENCH_LOCAL_DATASET", "").strip()
            if local_dir:
                self._dataset_cache[cache_key] = _load_local_jsonl(local_dir)
            else:
                from datasets import load_dataset  # type: ignore[import-untyped]

                dataset_path = DATASET_MAPPING.get(subset, subset)
                logger.info("Loading SWE-Bench dataset %s split=%s ...", dataset_path, split)
                self._dataset_cache[cache_key] = list(load_dataset(dataset_path, split=split))
            logger.info("Loaded %d instances.", len(self._dataset_cache[cache_key]))
        return self._dataset_cache[cache_key]

    def _find_instance(
        self,
        instances: list[dict[str, Any]],
        instance_id: str | None = None,
        index: int | None = None,
    ) -> dict[str, Any]:
        if instance_id is not None:
            for inst in instances:
                if inst["instance_id"] == instance_id:
                    return inst
            raise ValueError(
                f"instance_id '{instance_id}' not found. "
                f"Available (first 5): {[i['instance_id'] for i in instances[:5]]}"
            )
        idx = index if index is not None else 0
        if idx < 0 or idx >= len(instances):
            raise IndexError(f"index {idx} out of range (dataset has {len(instances)} instances)")
        return instances[idx]

    # ------------------------------------------------------------------
    # TaskEnvironment interface
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        subset: str = "lite",
        split: str = "dev",
        instance_id: str | None = None,
        index: int | None = None,
        timeout: int | None = None,
        container_timeout: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.cleanup()
        prune_swebench_docker_images()

        timeout = timeout or int(os.getenv("SWEBENCH_TIMEOUT", "60"))
        container_timeout = container_timeout or os.getenv("SWEBENCH_CONTAINER_TIMEOUT", "2h")

        instances = self._load_dataset(subset, split)
        self._instances = instances
        instance = self._find_instance(instances, instance_id=instance_id, index=index)
        self._instance = instance
        self._submitted = False

        image = get_swebench_docker_image_name(instance)
        self._session = DockerSession(
            image=image,
            timeout=timeout,
            container_timeout=container_timeout,
        )
        self._session.start()

        return self._observe_dict()

    def observe(self) -> dict[str, Any]:
        if self._instance is None:
            raise RuntimeError("Environment not initialized. Call env_reset() first.")
        return self._observe_dict()

    def step(self, *, command: str) -> dict[str, Any]:
        if self._session is None or self._instance is None:
            raise RuntimeError("Environment not initialized. Call env_reset() first.")
        if self._submitted:
            raise RuntimeError("Episode already submitted. Call env_reset() for a new instance.")

        if command.strip().lower() == "submit":
            return self._submit()

        result = self._session.exec_command(command)
        return {
            "task": "swebench",
            "output": result["output"],
            "returncode": result["returncode"],
            "done": False,
        }

    def next_sample(self) -> dict[str, Any]:
        self._idx += 1
        if self._idx >= len(self._instances):
            raise IndexError("No more instances. Call env_reset() with a new dataset/split.")
        inst = self._instances[self._idx]
        return self.reset(
            instance_id=inst["instance_id"],
            subset=self._current_subset(),
            split=self._current_split(),
        )

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def _submit(self) -> dict[str, Any]:
        assert self._session is not None
        instance_id = self._instance["instance_id"] if self._instance else ""
        result = self._session.exec_command("cd /testbed && git diff HEAD")
        patch = result["output"]
        self._submitted = True
        self.cleanup()
        if instance_id and patch.strip():
            _LAST_SUBMISSIONS[instance_id] = patch
        return {
            "task": "swebench",
            "output": f"Patch extracted ({len(patch)} chars).",
            "returncode": 0,
            "done": True,
            "submission": patch,
            "instance_id": instance_id,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _observe_dict(self) -> dict[str, Any]:
        inst = self._instance or {}
        return {
            "task": "swebench",
            "instance_id": inst.get("instance_id", ""),
            "problem_statement": inst.get("problem_statement", ""),
            "repo": inst.get("repo", ""),
            "version": inst.get("version", ""),
            "created_at": inst.get("created_at", ""),
            "cwd": "/testbed",
        }

    def _current_subset(self) -> str:
        for key, instances in self._dataset_cache.items():
            if instances is self._instances:
                return key.split("::")[0]
        return "lite"

    def _current_split(self) -> str:
        for key, instances in self._dataset_cache.items():
            if instances is self._instances:
                return key.split("::")[1]
        return "dev"

    def cleanup(self) -> None:
        if self._session is not None:
            self._session.cleanup()
            self._session = None

    def __del__(self) -> None:
        self.cleanup()
