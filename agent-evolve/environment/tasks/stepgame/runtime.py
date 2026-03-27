"""StepGame runtime helpers (prompt templates, evaluation helpers)."""

from __future__ import annotations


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


__all__ = ["build_single_episode_task_prompt"]

