"""CLWebBench runtime helpers."""

from __future__ import annotations

import json
import os
from typing import Any


def build_single_episode_task_prompt(
    *,
    env_name: str,
    seed: int,
    shuffle: bool = True,
    task_id: str | None = None,
    reward_mode: str = "binary",
) -> str:
    shuffle_str = "true" if shuffle else "false"
    task_id_arg = f", task_id='{task_id}'" if task_id else ""
    return (
        "You will solve exactly ONE CLWebBench task using env_* tools.\n"
        "Rules:\n"
        "- Use the env_* tools only.\n"
        "- Do NOT use bash/read/write/edit.\n"
        "- Submit your final action/state as JSON via env_step(answer=...).\n"
        "- After env_step, stop and output ONLY the JSON you submitted.\n"
        "\n"
        "Workflow:\n"
        f"1) Call env_reset(task='clwebbench', env='{env_name}'{task_id_arg}, "
        f"seed={seed}, shuffle={shuffle_str}, limit=1, reward_mode='{reward_mode}')\n"
        "2) Call env_observe() to read the task instruction and action format.\n"
        "3) Decide a valid JSON action/state.\n"
        "4) Call env_step(answer=YOUR_JSON_STRING).\n"
        "5) Output ONLY YOUR_JSON_STRING.\n"
    )


def _extract_last_step_result(trace: Any) -> dict[str, Any]:
    for tc in reversed(getattr(trace, "tool_calls_log", []) or []):
        if tc.get("tool") != "env_step":
            continue
        try:
            return json.loads(tc.get("result_preview", "{}"))
        except Exception:
            return {}
    return {}


def resolve_clwebbench(task: str) -> Any:
    """Return a RuntimeTaskHandler for clwebbench task strings, or None."""
    from ..runtime import RuntimeTaskHandler

    raw = (task or "").strip()
    raw_lower = raw.lower()
    if raw_lower != "clwebbench" and not raw_lower.startswith("clwebbench:"):
        return None

    env_name = os.getenv("CLWEBBENCH_ENV", "shopping")
    task_id = os.getenv("CLWEBBENCH_TASK_ID") or None
    if raw_lower.startswith("clwebbench:"):
        suffix = raw.split(":", 1)[1].strip()
        if suffix in {"shopping", "corpdesk"}:
            env_name = suffix
            task_id = None
        elif suffix:
            task_id = suffix

    seed_base = int(os.getenv("CLWEBBENCH_SEED", "0"))
    shuffle = os.getenv("CLWEBBENCH_SHUFFLE", "1").strip().lower() not in {"0", "false", "no"}
    reward_mode = os.getenv("CLWEBBENCH_REWARD_MODE", "binary")

    def build_episode_task(ep_index_1_based: int) -> str:
        return build_single_episode_task_prompt(
            env_name=env_name,
            task_id=task_id,
            seed=seed_base + ep_index_1_based - 1,
            shuffle=shuffle,
            reward_mode=reward_mode,
        )

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_step_result(trace)
        return float(data.get("reward", 0.0) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "CLWebBench: no env_step result found"
        return (
            f"CLWebBench: env={data.get('env')} task_id={data.get('task_id')} "
            f"reward_mode={data.get('reward_mode', 'binary')} "
            f"reward={float(data.get('reward', 0.0) or 0.0):.3f} "
            f"binary={float(data.get('binary_reward', 0.0) or 0.0):.3f} "
            f"fractional={float(data.get('fractional_reward', 0.0) or 0.0):.3f} "
            f"correct={bool(data.get('correct', False))} details={data.get('details')}"
        )

    return RuntimeTaskHandler(
        name="clwebbench",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
    )


__all__ = ["build_single_episode_task_prompt", "resolve_clwebbench"]
