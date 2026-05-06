"""Task environment registry — single point of registration for all task environments.

To add a new task environment, create a package under ``environment/tasks/<name>/``
that exports a ``register(registry)`` function, then call it from ``_auto_register``
below.  That is the **only** change needed outside the new package.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .base import TaskEnvironment

TaskFactory = Callable[[], TaskEnvironment]


@dataclass
class TaskEntry:
    """Everything the system needs to know about one task environment."""

    factory: TaskFactory
    tool_defs: list[dict] = field(default_factory=list)
    runtime_resolver: Callable[[str], Any] | None = None


class TaskEnvironmentRegistry:
    """Creates task adapters, routes calls to the active task, and serves
    task-specific tool schemas and runtime resolvers."""

    def __init__(self) -> None:
        self._entries: dict[str, TaskEntry] = {}
        self._instances: dict[str, TaskEnvironment] = {}
        self._active_task: str | None = None
        self._auto_register()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def _auto_register(self) -> None:
        """Import and register all known task packages.

        When adding a new environment, add **one** import + call here.
        """
        from .stepgame import register as _register_stepgame
        _register_stepgame(self)
        from .swebench import register as _register_swebench
        _register_swebench(self)
        from .terminal_bench import register as _register_terminal_bench
        _register_terminal_bench(self)
        from .terminal_bench_2 import register as _register_terminal_bench_2
        _register_terminal_bench_2(self)
        from .gpqa import register as _register_gpqa
        _register_gpqa(self)
        try:
            from .clwebbench import register as _register_clwebbench
            _register_clwebbench(self)
        except ModuleNotFoundError:
            # CLWebBench is optional and depends on a separate ``cwb``
            # checkout; skip on machines where it isn't installed (this
            # also covers macOS case-insensitive FS where the
            # ``CLWebBench`` directory shadow-collides with imports).
            pass
        from .omni_math import register as _register_omni_math
        _register_omni_math(self)
        from .ifbench import register as _register_ifbench
        _register_ifbench(self)
        from .ifeval import register as _register_ifeval
        _register_ifeval(self)
        from .alpaca_eval import register as _register_alpaca_eval
        _register_alpaca_eval(self)

    def register(
        self,
        name: str,
        factory: TaskFactory,
        tool_defs: list[dict] | None = None,
        runtime_resolver: Callable[[str], Any] | None = None,
    ) -> None:
        self._entries[name] = TaskEntry(
            factory=factory,
            tool_defs=tool_defs or [],
            runtime_resolver=runtime_resolver,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def supported_tasks(self) -> list[str]:
        return sorted(self._entries.keys())

    def tool_defs_for(self, task: str | None) -> list[dict]:
        """Return the task-specific tool schemas (empty list if unknown)."""
        if task and task in self._entries:
            return list(self._entries[task].tool_defs)
        return []

    def resolve_runtime(self, task_str: str) -> Any:
        """Try each registered runtime resolver until one matches."""
        for entry in self._entries.values():
            if entry.runtime_resolver is not None:
                handler = entry.runtime_resolver(task_str)
                if handler is not None:
                    return handler
        return None

    # ------------------------------------------------------------------
    # Gym-style session API
    # ------------------------------------------------------------------

    def _get_or_create(self, task: str) -> TaskEnvironment:
        if task not in self._entries:
            supported = ", ".join(self.supported_tasks())
            raise ValueError(f"Unknown task '{task}'. Supported tasks: {supported}")
        if task not in self._instances:
            self._instances[task] = self._entries[task].factory()
        return self._instances[task]

    def reset(self, task: str, **kwargs: Any) -> dict[str, Any]:
        env = self._get_or_create(task)
        self._active_task = task
        return env.reset(**kwargs)

    def observe(self) -> dict[str, Any]:
        return self._active_env().observe()

    def step(self, **kwargs: Any) -> dict[str, Any]:
        return self._active_env().step(**kwargs)

    def next_sample(self) -> dict[str, Any]:
        return self._active_env().next_sample()

    def _active_env(self) -> TaskEnvironment:
        if self._active_task is None:
            raise RuntimeError("No active task. Call env_reset(task=...) first.")
        return self._get_or_create(self._active_task)


# ------------------------------------------------------------------
# Module-level singleton so all code shares one registry instance.
# ------------------------------------------------------------------

_default_registry: TaskEnvironmentRegistry | None = None


def get_default_registry() -> TaskEnvironmentRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = TaskEnvironmentRegistry()
    return _default_registry
