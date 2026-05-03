"""Omni-MATH runtime helpers."""

from __future__ import annotations

import json
import os
from typing import Any

from .env import DEFAULT_DATASET, DEFAULT_SPLIT


def build_single_episode_task_prompt(
    *,
    split: str,
    seed: int,
    shuffle: bool = True,
    sample_index: int | None = None,
    dataset: str = DEFAULT_DATASET,
    local_dataset: str | None = None,
) -> str:
    shuffle_str = "true" if shuffle else "false"
    local_arg = f", local_dataset='{local_dataset}'" if local_dataset else ""
    sample_index_arg = f", sample_index={sample_index}" if sample_index is not None else ""
    return (
        "You will solve exactly ONE Omni-MATH olympiad-style math problem using tools.\n"
        "Rules:\n"
        "- Use the env_* tools only.\n"
        "- Do NOT use bash/read/write/edit.\n"
        "- After env_step(answer=...), stop and output ONLY the final answer.\n"
        "\n"
        "Workflow:\n"
        f"1) Call env_reset(task='omni_math', split='{split}', seed={seed}, "
        f"shuffle={shuffle_str}, limit=1{sample_index_arg}, dataset='{dataset}'{local_arg})\n"
        "2) Call env_observe() to get the problem.\n"
        "3) Solve carefully.\n"
        "4) Call env_step(answer=YOUR_FINAL_ANSWER).\n"
        "5) Output ONLY YOUR_FINAL_ANSWER.\n"
    )


def _extract_last_step_result(trace: Any) -> dict[str, Any]:
    for tc in reversed(getattr(trace, "tool_calls_log", []) or []):
        if tc.get("tool") != "env_step":
            continue
        try:
            data = json.loads(tc.get("result_preview", "{}"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("task") == "omni_math":
            return data
    return {}


def resolve_omni_math(task: str) -> Any:
    """Return a RuntimeTaskHandler for ``omni_math`` / ``omni_math:<split>``."""
    from ..runtime import RuntimeTaskHandler

    raw = (task or "").strip().lower().replace("-", "_")
    if raw != "omni_math" and not raw.startswith("omni_math:"):
        return None

    split = os.getenv("OMNI_MATH_SPLIT", DEFAULT_SPLIT)
    if raw.startswith("omni_math:"):
        split = raw.split(":", 1)[1].strip() or DEFAULT_SPLIT

    seed_base = int(os.getenv("OMNI_MATH_SEED", "0"))
    shuffle = os.getenv("OMNI_MATH_SHUFFLE", "1").strip().lower() not in {"0", "false", "no"}
    dataset = os.getenv("OMNI_MATH_DATASET", DEFAULT_DATASET)
    local_dataset = os.getenv("OMNI_MATH_LOCAL_DATASET") or None

    def build_episode_task(ep_index_1_based: int) -> str:
        return build_single_episode_task_prompt(
            split=split,
            seed=seed_base + ep_index_1_based - 1,
            shuffle=False,
            sample_index=ep_index_1_based - 1,
            dataset=dataset,
            local_dataset=local_dataset,
        )

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_step_result(trace)
        return float(data.get("reward", 0.0) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "Omni-MATH: no env_step result found"
        return (
            f"Omni-MATH: split={split} reward={float(data.get('reward', 0.0) or 0.0):.1f} "
            f"correct={bool(data.get('correct', False))} pred={data.get('pred')} gold={data.get('gold')}"
        )

    return RuntimeTaskHandler(
        name="omni_math",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
    )


__all__ = ["build_single_episode_task_prompt", "resolve_omni_math"]
