"""CLWebBench task package."""

from __future__ import annotations

from .env import CLWebBenchEnvironment
from .runtime import build_single_episode_task_prompt, resolve_clwebbench
from .tool_library import TOOL_DEFS as CLWEBBENCH_TOOL_DEFS


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="clwebbench",
        factory=lambda: CLWebBenchEnvironment(),
        tool_defs=CLWEBBENCH_TOOL_DEFS,
        runtime_resolver=resolve_clwebbench,
    )


__all__ = [
    "CLWebBenchEnvironment",
    "build_single_episode_task_prompt",
    "resolve_clwebbench",
    "CLWEBBENCH_TOOL_DEFS",
    "register",
]
