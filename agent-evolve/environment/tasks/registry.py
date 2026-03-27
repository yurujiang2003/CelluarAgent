"""Task environment registry and active-session router."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .base import TaskEnvironment
from .stepgame import StepGameEnvironment

TaskFactory = Callable[[], TaskEnvironment]


class TaskEnvironmentRegistry:
    """Creates task adapters and routes calls to the active task."""

    def __init__(self, dataset_root: Path):
        self.dataset_root = dataset_root
        self._factories: dict[str, TaskFactory] = {
            "stepgame": lambda: StepGameEnvironment(self.dataset_root / "stepgame"),
        }
        self._instances: dict[str, TaskEnvironment] = {}
        self._active_task: str | None = None

    def supported_tasks(self) -> list[str]:
        return sorted(self._factories.keys())

    def _get_or_create(self, task: str) -> TaskEnvironment:
        if task not in self._factories:
            supported = ", ".join(self.supported_tasks())
            raise ValueError(f"Unknown task '{task}'. Supported tasks: {supported}")
        if task not in self._instances:
            self._instances[task] = self._factories[task]()
        return self._instances[task]

    def reset(self, task: str, **kwargs: Any) -> dict[str, Any]:
        env = self._get_or_create(task)
        self._active_task = task
        return env.reset(**kwargs)

    def observe(self) -> dict[str, Any]:
        env = self._active_env()
        return env.observe()

    def step(self, **kwargs: Any) -> dict[str, Any]:
        env = self._active_env()
        return env.step(**kwargs)

    def next_sample(self) -> dict[str, Any]:
        env = self._active_env()
        return env.next_sample()

    def _active_env(self) -> TaskEnvironment:
        if self._active_task is None:
            raise RuntimeError("No active task. Call env_reset(task=...) first.")
        return self._get_or_create(self._active_task)

