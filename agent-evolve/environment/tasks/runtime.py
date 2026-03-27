"""Runtime task adapters for auto-run task specialization.

This layer lets main.py stay generic while task-specific episode behavior
is added in one place.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable

from .stepgame.runtime import build_single_episode_task_prompt


@dataclass
class RuntimeTaskHandler:
    """Task-specialized hooks used by the auto-run loop."""

    name: str
    build_episode_task: Callable[[int], str]
    extract_outcome: Callable[[Any], float | None]
    format_episode_status: Callable[[Any], str | None]
    build_validation_tasks: Callable[[int], list[str]] | None = None
    score_trace: Callable[[Any], float] | None = None


def _extract_last_step_result(trace: Any) -> dict[str, Any]:
    for tc in reversed(getattr(trace, "tool_calls_log", []) or []):
        if tc.get("tool") not in {"env_step", "stepgame_step"}:
            continue
        try:
            return json.loads(tc.get("result_preview", "{}"))
        except Exception:
            return {}
    return {}


def _resolve_stepgame(task: str) -> RuntimeTaskHandler | None:
    raw = (task or "").strip().lower()
    if raw != "stepgame" and not raw.startswith("stepgame:"):
        return None

    split = os.getenv("STEPGAME_SPLIT", "validation")
    if raw.startswith("stepgame:"):
        split = raw.split(":", 1)[1].strip() or "validation"

    seed_base = int(os.getenv("STEPGAME_SEED", "0"))
    shuffle = os.getenv("STEPGAME_SHUFFLE", "1").strip().lower() not in {"0", "false", "no"}
    val_split = os.getenv("STEPGAME_VAL_SPLIT", "validation")
    val_tasks_n = int(os.getenv("STEPGAME_VAL_TASKS", "20"))

    def build_episode_task(ep_index_1_based: int) -> str:
        return build_single_episode_task_prompt(
            split=split,
            seed=seed_base + ep_index_1_based - 1,
            shuffle=shuffle,
        )

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_step_result(trace)
        return float(data.get("reward", 0.0) or 0.0)

    def score_trace(trace: Any) -> float:
        # For StepGame, reward is already a scalar accuracy signal.
        return float(extract_outcome(trace) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "StepGame: no env_step result found"
        return (
            f"StepGame: split={split} reward={float(data.get('reward', 0.0) or 0.0):.1f} "
            f"correct={bool(data.get('correct', False))} pred={data.get('pred')} gold={data.get('gold')}"
        )

    def build_validation_tasks(_: int) -> list[str]:
        # Fixed validation set prompts to evaluate keep/revert decisions.
        # Uses deterministic seeds so comparisons are meaningful.
        return [
            build_single_episode_task_prompt(
                split=val_split,
                seed=seed_base + 10_000 + i,
                shuffle=False,
            )
            for i in range(val_tasks_n)
        ]

    return RuntimeTaskHandler(
        name="stepgame",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
        build_validation_tasks=build_validation_tasks,
        score_trace=score_trace,
    )


_RUNTIME_RESOLVERS = [
    _resolve_stepgame,
]


def resolve_runtime_task(task: str) -> RuntimeTaskHandler | None:
    """Resolve a runtime task handler for task string, if any."""
    for resolver in _RUNTIME_RESOLVERS:
        handler = resolver(task)
        if handler is not None:
            return handler
    return None

