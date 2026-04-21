"""GPQA task package."""

from __future__ import annotations

from .env import GPQAEnvironment
from .runtime import build_single_episode_task_prompt, resolve_gpqa
from .tool_library import TOOL_DEFS as GPQA_TOOL_DEFS


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="gpqa",
        factory=lambda: GPQAEnvironment(),
        tool_defs=GPQA_TOOL_DEFS,
        runtime_resolver=resolve_gpqa,
    )


__all__ = [
    "GPQAEnvironment",
    "build_single_episode_task_prompt",
    "resolve_gpqa",
    "GPQA_TOOL_DEFS",
    "register",
]
