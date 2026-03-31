"""SWE-Bench task package (Docker-based code-repair environment).

Exposes a ``register(registry)`` function called by the central
``TaskEnvironmentRegistry`` during auto-registration.
"""
from __future__ import annotations

from .env import SWEBenchEnvironment
from .runtime import resolve_swebench
from .tool_library import TOOL_DEFS as SWEBENCH_TOOL_DEFS


def register(registry: object) -> None:
    """Register SWE-Bench with the task environment registry."""
    registry.register(  # type: ignore[attr-defined]
        name="swebench",
        factory=lambda: SWEBenchEnvironment(),
        tool_defs=SWEBENCH_TOOL_DEFS,
        runtime_resolver=resolve_swebench,
    )


__all__ = [
    "SWEBenchEnvironment",
    "resolve_swebench",
    "SWEBENCH_TOOL_DEFS",
    "register",
]
