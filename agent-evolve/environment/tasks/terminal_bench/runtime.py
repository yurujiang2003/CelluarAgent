"""Terminal-Bench runtime helpers (resolver, prompt builder, outcome extraction).

Hooks called by ``main.py``'s auto-run loop and by ``evolve/engine.py``.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _load_instance_by_index(ep: int) -> dict[str, Any]:
    from .env import _load_dataset

    if ep < 1:
        raise ValueError(f"episode index must be >= 1, got {ep}")
    rows = _load_dataset()
    if not rows:
        raise RuntimeError("No terminal-bench instances — run prepare_tb_dataset.py first.")
    return rows[(ep - 1) % len(rows)]


def _load_instance_by_id(task_id: str) -> dict[str, Any]:
    from .env import _load_dataset

    rows = _load_dataset()
    for inst in rows:
        if inst.get("task_id") == task_id:
            return inst
    sample = [inst.get("task_id") for inst in rows[:5]]
    raise ValueError(f"task_id {task_id!r} not found. First 5: {sample}")


def build_episode_prompt(instance: dict[str, Any], *, subset: str) -> str:
    task_id = instance["task_id"]
    instruction = instance.get("instruction", "")
    difficulty = instance.get("difficulty", "")
    tags = ", ".join(instance.get("tags") or [])

    return (
        "You will solve a terminal-based task inside a Docker container.\n\n"
        "## Rules\n"
        "- Use ONLY the env_* tools. Do NOT directly use bash/read_file/write_file/edit_file.\n"
        "- All commands run in /app inside the `client` container.\n"
        "- Tests live in /tests/ and are run via command='submit'.\n"
        "- Submit ends the episode — you cannot step further afterward.\n\n"
        "## Workflow\n"
        f"1) Call env_reset(task='terminal_bench', task_id='{task_id}', subset='{subset}').\n"
        "2) Read the instruction from env_reset's response.\n"
        "3) Use env_step(command='...') to explore the container and implement the task.\n"
        "4) When done, call env_step(command='submit') to run the test script.\n\n"
        "## Task\n"
        f"- ID: {task_id}\n"
        f"- Difficulty: {difficulty}\n"
        f"- Tags: {tags}\n\n"
        "## Instruction\n"
        f"<instruction>\n{instruction}\n</instruction>\n"
    )


def _extract_last_submit(trace: Any) -> dict[str, Any]:
    """Find the last env_step('submit') result in the trace.

    Reads from ``trace.tool_calls_log`` with a fallback to ``_LAST_SUBMISSIONS``
    if the result_preview JSON was truncated.
    """
    tool_log = getattr(trace, "tool_calls_log", []) or []
    for tc in reversed(tool_log):
        if tc.get("tool") != "env_step":
            continue
        args = tc.get("args", {})
        is_submit = (
            isinstance(args, dict)
            and str(args.get("command", "")).strip().lower() == "submit"
        )
        try:
            data = json.loads(tc.get("result_preview", "{}"))
        except Exception:
            data = {}
        if is_submit or data.get("done"):
            if not data.get("task_id"):
                data["task_id"] = _recover_task_id(tool_log)
            return data
    return {}


def _recover_task_id(
    tool_log: list[dict], *, allow_submission_fallback: bool = True
) -> str:
    """Recover the task_id for the current episode.

    Preferred source is the agent's most recent ``env_reset`` call — that arg
    is pinned by ``build_episode_task``'s prompt. Only fall back to the
    ``_LAST_SUBMISSIONS`` store when we know a submission happened in THIS
    episode (truncated ``_extract_last_submit`` payload); disable it for
    no-submit paths to avoid bleeding the previous episode's id into this
    episode's evidence.
    """
    for tc in reversed(tool_log):
        if tc.get("tool") == "env_reset":
            args = tc.get("args", {})
            if isinstance(args, dict) and args.get("task_id"):
                return str(args["task_id"])
    if allow_submission_fallback:
        from .env import _LAST_SUBMISSIONS
        if _LAST_SUBMISSIONS:
            return next(reversed(_LAST_SUBMISSIONS))
    return ""


def resolve_terminal_bench(task_str: str) -> Any:
    """Return a ``RuntimeTaskHandler`` for ``terminal_bench[:task_id]``, or ``None``."""
    from ..runtime import RuntimeTaskHandler

    raw = (task_str or "").strip().lower()
    if raw != "terminal_bench" and not raw.startswith("terminal_bench:"):
        return None

    pinned_task_id = ""
    if raw.startswith("terminal_bench:"):
        pinned_task_id = raw.split(":", 1)[1].strip()
    pinned_task_id = pinned_task_id or os.getenv("TB_TASK_ID", "").strip()

    subset = os.getenv("TB_SUBSET", "core-v0.1.1")

    _cache: dict[int, dict[str, Any]] = {}

    def _get_instance(ep: int) -> dict[str, Any]:
        if ep in _cache:
            return _cache[ep]
        if pinned_task_id:
            inst = _load_instance_by_id(pinned_task_id)
        else:
            inst = _load_instance_by_index(ep)
        _cache[ep] = inst
        return inst

    def build_episode_task(ep: int) -> str:
        return build_episode_prompt(_get_instance(ep), subset=subset)

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_submit(trace)
        if not data:
            return 0.0
        if "reward" in data:
            try:
                return float(data["reward"])
            except (TypeError, ValueError):
                pass
        # Fallback: check _LAST_SUBMISSIONS store.
        task_id = data.get("task_id", "")
        if task_id:
            from .env import _LAST_SUBMISSIONS
            entry = _LAST_SUBMISSIONS.get(task_id)
            if entry is not None:
                return float(entry.get("reward", 0.0))
        return 0.0

    def score_trace(trace: Any) -> float:
        return float(extract_outcome(trace) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_submit(trace)
        if not data:
            return "terminal_bench: no submission detected (score=0.0)"

        task_id = data.get("task_id", "?")
        counts = data.get("test_results") or {}
        if not counts and task_id:
            from .env import _LAST_SUBMISSIONS
            entry = _LAST_SUBMISSIONS.get(task_id, {})
            counts = entry.get("test_results", {})

        reward = extract_outcome(trace) or 0.0
        summary = (
            f"passed={counts.get('passed', 0)} failed={counts.get('failed', 0)} "
            f"errors={counts.get('errors', 0)} skipped={counts.get('skipped', 0)}"
        )
        return f"terminal_bench: task={task_id} {summary} score={reward}"

    def build_evidence(trace: Any) -> list[str]:
        data = _extract_last_submit(trace)
        if not data:
            # No submit call. Scan env_reset args for the pinned task_id so
            # the reflection for a no-submit failure still attributes the
            # trace to a specific task. Cross-episode fallback to
            # _LAST_SUBMISSIONS is disabled here — it would lie on any
            # no-submit episode that follows a successful submission.
            tool_log = getattr(trace, "tool_calls_log", []) or []
            task_id = _recover_task_id(tool_log, allow_submission_fallback=False)
            evidence = ["tb_submission=none (agent did not call submit)"]
            if task_id:
                evidence.insert(0, f"tb_task={task_id}")
            return evidence

        task_id = data.get("task_id", "")
        counts = data.get("test_results") or {}
        if not counts and task_id:
            from .env import _LAST_SUBMISSIONS
            entry = _LAST_SUBMISSIONS.get(task_id, {})
            counts = entry.get("test_results", {})

        evidence = [f"tb_task={task_id}"]
        if counts:
            evidence.append(
                f"tb_counts=passed={counts.get('passed', 0)},"
                f"failed={counts.get('failed', 0)},"
                f"errors={counts.get('errors', 0)},"
                f"skipped={counts.get('skipped', 0)}"
            )
        rc = data.get("returncode")
        if rc is not None:
            evidence.append(f"tb_returncode={rc}")
        err = data.get("error")
        if err:
            evidence.append(f"tb_error={str(err)[:200]}")
        return evidence

    return RuntimeTaskHandler(
        name="terminal_bench",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
        build_validation_tasks=None,
        score_trace=score_trace,
        build_evidence=build_evidence,
    )


__all__ = ["build_episode_prompt", "resolve_terminal_bench"]
