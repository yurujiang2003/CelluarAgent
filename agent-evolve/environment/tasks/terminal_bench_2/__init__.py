"""Terminal-Bench 2.0 task package (raw `docker run`-based terminal environment).

Exposes a ``register(registry)`` function called by the central
``TaskEnvironmentRegistry`` during auto-registration.
"""
from __future__ import annotations

from .env import TerminalBench2Environment
from .runtime import resolve_terminal_bench_2
from .tool_library import TOOL_DEFS as TERMINAL_BENCH_2_TOOL_DEFS


def register(registry: object) -> None:
    """Register terminal-bench-2 with the task environment registry."""
    registry.register(  # type: ignore[attr-defined]
        name="terminal_bench_2",
        factory=lambda: TerminalBench2Environment(),
        tool_defs=TERMINAL_BENCH_2_TOOL_DEFS,
        runtime_resolver=resolve_terminal_bench_2,
    )


__all__ = [
    "TerminalBench2Environment",
    "resolve_terminal_bench_2",
    "TERMINAL_BENCH_2_TOOL_DEFS",
    "register",
]
