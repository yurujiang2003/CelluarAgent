"""CLWebBench runtime helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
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


def _task_number(task_id: str) -> int | None:
    try:
        return int(str(task_id).rsplit("_", 1)[-1])
    except (TypeError, ValueError):
        return None


def _split_bounds(split: str) -> tuple[int | None, int | None]:
    normalized = (split or "all").strip().lower()
    if normalized in {"all", "full", "*"}:
        return None, None
    if normalized == "train":
        return 1, 100
    if normalized == "test":
        return 101, None
    raise ValueError(
        f"Unsupported CLWebBench split={split!r}; expected one of all/train/test."
    )


def _load_split_task_ids(*, env_name: str, split: str, seed_base: int, shuffle: bool) -> list[str]:
    from .env import DEFAULT_CLWEBBENCH_ROOT, _ensure_clwebbench_on_path, _resolve_clwebbench_root

    configured_root = os.getenv("CLWEBBENCH_ROOT")
    root = _resolve_clwebbench_root(
        DEFAULT_CLWEBBENCH_ROOT if not configured_root else Path(configured_root)
    )
    _ensure_clwebbench_on_path(root)

    from cwb.tasks.registry import TaskRegistry  # type: ignore[import-not-found]

    lo, hi = _split_bounds(split)
    registry = TaskRegistry()
    ids: list[str] = []
    for task in registry.list_by_env(env_name):
        task_num = _task_number(task.task_id)
        if task_num is None:
            continue
        if lo is not None and task_num < lo:
            continue
        if hi is not None and task_num > hi:
            continue
        ids.append(task.task_id)
    if shuffle:
        rng = random.Random(seed_base)
        rng.shuffle(ids)
    return ids


def resolve_clwebbench(task: str) -> Any:
    """Return a RuntimeTaskHandler for clwebbench task strings, or None."""
    from ..runtime import RuntimeTaskHandler

    raw = (task or "").strip()
    raw_lower = raw.lower()
    if raw_lower != "clwebbench" and not raw_lower.startswith("clwebbench:"):
        return None

    env_name = os.getenv("CLWEBBENCH_ENV", "shopping")
    task_id = os.getenv("CLWEBBENCH_TASK_ID") or None
    split = os.getenv("CLWEBBENCH_SPLIT", "all").strip().lower()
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
    split_task_ids: list[str] | None = None
    if task_id is None and split not in {"", "all", "full", "*"}:
        split_task_ids = _load_split_task_ids(
            env_name=env_name,
            split=split,
            seed_base=seed_base,
            shuffle=shuffle,
        )
        if not split_task_ids:
            raise RuntimeError(
                f"No CLWebBench tasks found for env={env_name!r} split={split!r}."
            )

    def build_episode_task(ep_index_1_based: int) -> str:
        episode_task_id = task_id
        if split_task_ids is not None:
            episode_task_id = split_task_ids[(ep_index_1_based - 1) % len(split_task_ids)]
        return build_single_episode_task_prompt(
            env_name=env_name,
            task_id=episode_task_id,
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
