"""Runtime task handler — generic dataclass used by main.py's auto-run loop.

Task-specific resolver functions live inside each task package
(e.g. ``stepgame/runtime.py``).  The registry dispatches to them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class RuntimeTaskHandler:
    """Task-specialized hooks used by the auto-run loop."""

    name: str
    build_episode_task: Callable[[int], str]
    extract_outcome: Callable[[Any], float | None]
    format_episode_status: Callable[[Any], str | None]
    build_validation_tasks: Callable[[int], list[str]] | None = None
    score_trace: Callable[[Any], float] | None = None
    build_evidence: Callable[[Any], list[str]] | None = None


def resolve_runtime_task(task: str) -> RuntimeTaskHandler | None:
    """Resolve a runtime task handler by delegating to the registry."""
    from .registry import get_default_registry
    return get_default_registry().resolve_runtime(task)
