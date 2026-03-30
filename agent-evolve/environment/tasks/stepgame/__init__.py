"""StepGame task package (env + tools + runtime + data).

Exposes a ``register(registry)`` function that the central
``TaskEnvironmentRegistry`` calls during auto-registration.
"""
from __future__ import annotations

from .env import StepGameEnvironment
from .runtime import build_single_episode_task_prompt, resolve_stepgame
from .tool_library import TOOL_DEFS as STEPGAME_TOOL_DEFS


def register(registry: object) -> None:
    """Register StepGame with the task environment registry."""
    registry.register(  # type: ignore[attr-defined]
        name="stepgame",
        factory=lambda: StepGameEnvironment(),
        tool_defs=STEPGAME_TOOL_DEFS,
        runtime_resolver=resolve_stepgame,
    )


__all__ = [
    "StepGameEnvironment",
    "build_single_episode_task_prompt",
    "resolve_stepgame",
    "STEPGAME_TOOL_DEFS",
    "register",
]
