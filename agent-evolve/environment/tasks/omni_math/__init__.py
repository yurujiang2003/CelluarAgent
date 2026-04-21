"""Omni-MATH task package."""

from __future__ import annotations

from .env import OmniMathEnvironment
from .runtime import build_single_episode_task_prompt, resolve_omni_math
from .tool_library import TOOL_DEFS as OMNI_MATH_TOOL_DEFS


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="omni_math",
        factory=lambda: OmniMathEnvironment(),
        tool_defs=OMNI_MATH_TOOL_DEFS,
        runtime_resolver=resolve_omni_math,
    )


__all__ = [
    "OmniMathEnvironment",
    "build_single_episode_task_prompt",
    "resolve_omni_math",
    "OMNI_MATH_TOOL_DEFS",
    "register",
]
