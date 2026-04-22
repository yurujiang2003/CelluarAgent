"""Terminal-Bench task package (docker-compose-based terminal environment).

Exposes a ``register(registry)`` function called by the central
``TaskEnvironmentRegistry`` during auto-registration.
"""
from __future__ import annotations

from .env import TerminalBenchEnvironment
from .runtime import resolve_terminal_bench
from .tool_library import TOOL_DEFS as TERMINAL_BENCH_TOOL_DEFS


def register(registry: object) -> None:
    """Register terminal-bench with the task environment registry."""
    registry.register(  # type: ignore[attr-defined]
        name="terminal_bench",
        factory=lambda: TerminalBenchEnvironment(),
        tool_defs=TERMINAL_BENCH_TOOL_DEFS,
        runtime_resolver=resolve_terminal_bench,
    )


__all__ = [
    "TerminalBenchEnvironment",
    "resolve_terminal_bench",
    "TERMINAL_BENCH_TOOL_DEFS",
    "register",
]
