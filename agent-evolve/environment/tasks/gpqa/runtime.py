"""GPQA runtime helpers."""

from __future__ import annotations

import json
import os
from typing import Any

from .env import DEFAULT_CONFIG, DEFAULT_DATASET


def build_single_episode_task_prompt(
    *,
    split: str,
    seed: int,
    shuffle: bool = True,
    dataset: str = DEFAULT_DATASET,
    config: str = DEFAULT_CONFIG,
    local_dataset: str | None = None,
) -> str:
    shuffle_str = "true" if shuffle else "false"
    local_arg = f", local_dataset='{local_dataset}'" if local_dataset else ""
    return (
        "You will solve exactly ONE GPQA multiple-choice science problem using tools.\n"
        "Rules:\n"
        "- Use the env_* tools only.\n"
        "- Do NOT use bash/read/write/edit.\n"
        "- Choose exactly one option label from A, B, C, or D.\n"
        "- After env_step(answer=...), stop and output ONLY the chosen label.\n"
        "\n"
        "Workflow:\n"
        f"1) Call env_reset(task='gpqa', split='{split}', seed={seed}, "
        f"shuffle={shuffle_str}, limit=1, dataset='{dataset}', config='{config}'{local_arg})\n"
        "2) Call env_observe() to get the question and choices.\n"
        "3) Reason privately and decide one label.\n"
        "4) Call env_step(answer=YOUR_LABEL).\n"
        "5) Output ONLY YOUR_LABEL.\n"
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


def resolve_gpqa(task: str) -> Any:
    """Return a RuntimeTaskHandler for ``gpqa`` / ``gpqa:<split>``, or None."""
    from ..runtime import RuntimeTaskHandler

    raw = (task or "").strip().lower()
    if raw != "gpqa" and not raw.startswith("gpqa:"):
        return None

    split = os.getenv("GPQA_SPLIT", "train")
    if raw.startswith("gpqa:"):
        split = raw.split(":", 1)[1].strip() or "train"

    seed_base = int(os.getenv("GPQA_SEED", "0"))
    shuffle = os.getenv("GPQA_SHUFFLE", "1").strip().lower() not in {"0", "false", "no"}
    dataset = os.getenv("GPQA_DATASET", DEFAULT_DATASET)
    config = os.getenv("GPQA_CONFIG", DEFAULT_CONFIG)
    local_dataset = os.getenv("GPQA_LOCAL_DATASET") or None

    def build_episode_task(ep_index_1_based: int) -> str:
        return build_single_episode_task_prompt(
            split=split,
            seed=seed_base + ep_index_1_based - 1,
            shuffle=shuffle,
            dataset=dataset,
            config=config,
            local_dataset=local_dataset,
        )

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_step_result(trace)
        return float(data.get("reward", 0.0) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "GPQA: no env_step result found"
        return (
            f"GPQA: split={split} reward={float(data.get('reward', 0.0) or 0.0):.1f} "
            f"correct={bool(data.get('correct', False))} pred={data.get('pred')} gold={data.get('gold')}"
        )

    return RuntimeTaskHandler(
        name="gpqa",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
    )


__all__ = ["build_single_episode_task_prompt", "resolve_gpqa"]
