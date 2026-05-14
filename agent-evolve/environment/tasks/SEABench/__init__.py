"""SEABench task package."""

from __future__ import annotations

from .env import SEABenchEnvironment
from .runtime import build_single_episode_task_prompt, resolve_seabench
from .tool_library import TOOL_DEFS as SEABENCH_TOOL_DEFS


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="seabench",
        factory=lambda: SEABenchEnvironment(),
        tool_defs=SEABENCH_TOOL_DEFS,
        runtime_resolver=resolve_seabench,
    )


__all__ = [
    "SEABenchEnvironment",
    "build_single_episode_task_prompt",
    "resolve_seabench",
    "SEABENCH_TOOL_DEFS",
    "register",
]
