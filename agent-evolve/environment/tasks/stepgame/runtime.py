"""StepGame runtime helpers (prompt templates, resolver, evaluation)."""
from __future__ import annotations

import json
import os
from typing import Any


def build_single_episode_task_prompt(split: str, seed: int, shuffle: bool = True) -> str:
    """Prompt template for one-question StepGame episodes via env tools."""
    shuffle_str = "true" if shuffle else "false"
    return (
        "You will solve exactly ONE StepGame problem using tools.\n"
        "Rules:\n"
        "- Use the env_* tools only.\n"
        "- Do NOT use bash/read/write/edit.\n"
        "- After env_step(answer=...), stop and output ONLY the predicted label.\n"
        "\n"
        "Workflow:\n"
        f"1) Call env_reset(task='stepgame', split='{split}', seed={seed}, shuffle={shuffle_str}, limit=1)\n"
        "2) Call env_observe() to get story+question+options.\n"
        "3) Decide one label from options.\n"
        "4) Call env_step(answer=YOUR_LABEL).\n"
        "5) Output ONLY YOUR_LABEL (lowercase).\n"
    )


def _extract_last_step_result(trace: Any) -> dict[str, Any]:
    """Find the last env_step (or legacy stepgame_step) result in a trace."""
    for tc in reversed(getattr(trace, "tool_calls_log", []) or []):
        if tc.get("tool") not in {"env_step", "stepgame_step"}:
            continue
        try:
            return json.loads(tc.get("result_preview", "{}"))
        except Exception:
            return {}
    return {}


def resolve_stepgame(task: str) -> Any:
    """Return a RuntimeTaskHandler for ``stepgame`` / ``stepgame:<split>``, or None."""
    from ..runtime import RuntimeTaskHandler

    raw = (task or "").strip().lower()
    if raw != "stepgame" and not raw.startswith("stepgame:"):
        return None

    split = os.getenv("STEPGAME_SPLIT", "validation")
    if raw.startswith("stepgame:"):
        split = raw.split(":", 1)[1].strip() or "validation"

    seed_base = int(os.getenv("STEPGAME_SEED", "0"))
    shuffle = os.getenv("STEPGAME_SHUFFLE", "1").strip().lower() not in {"0", "false", "no"}

    def build_episode_task(ep_index_1_based: int) -> str:
        return build_single_episode_task_prompt(
            split=split,
            seed=seed_base + ep_index_1_based - 1,
            shuffle=shuffle,
        )

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_step_result(trace)
        return float(data.get("reward", 0.0) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "StepGame: no env_step result found"
        return (
            f"StepGame: split={split} reward={float(data.get('reward', 0.0) or 0.0):.1f} "
            f"correct={bool(data.get('correct', False))} pred={data.get('pred')} gold={data.get('gold')}"
        )

    # No build_validation_tasks / score_trace: EvolveEngine.test() spins a fresh
    # AgentLoop without EnvironmentRuntime(active_task=...), so env_* tools would
    # be missing and validation scores would be wrong. Omitting hooks makes
    # main.py skip validation kwargs → proposals enter probation (apply sticks
    # until manually reviewed). Re-enable when test() shares the same env runtime.

    return RuntimeTaskHandler(
        name="stepgame",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
    )


__all__ = ["build_single_episode_task_prompt", "resolve_stepgame"]
