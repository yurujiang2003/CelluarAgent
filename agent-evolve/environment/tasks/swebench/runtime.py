"""SWE-Bench runtime helpers (resolver, prompt builder, outcome extraction)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from .docker_utils import DATASET_MAPPING

logger = logging.getLogger(__name__)


def _load_instance(subset: str, split: str, index: int) -> dict[str, Any]:
    """Load a single instance, preferring a local JSONL when available."""
    local_dir = os.getenv("SWEBENCH_LOCAL_DATASET", "").strip()
    if local_dir:
        from .env import _load_local_jsonl

        instances = _load_local_jsonl(local_dir)
    else:
        from datasets import load_dataset  # type: ignore[import-untyped]

        dataset_path = DATASET_MAPPING.get(subset, subset)
        instances = list(load_dataset(dataset_path, split=split))

    if index < 0 or index >= len(instances):
        raise IndexError(f"index {index} out of range ({len(instances)} instances)")
    return instances[index]


def build_episode_prompt(instance: dict[str, Any], subset: str, split: str) -> str:
    """Build the agent prompt for one SWE-Bench episode."""
    instance_id = instance["instance_id"]
    problem = instance.get("problem_statement", "")
    repo = instance.get("repo", "")
    version = instance.get("version", "")

    return (
        "You will solve a GitHub issue inside a Docker container.\n\n"
        "## Rules\n"
        "- Use ONLY the env_* tools. Do NOT directly use bash/read_file/write_file/edit_file.\n"
        "- All commands run in /testbed inside the container.\n"
        "- When you are done, call env_step(command='submit') to extract your patch.\n\n"
        "## Workflow\n"
        f"1) Call env_reset(task='swebench', instance_id='{instance_id}', "
        f"subset='{subset}', split='{split}') to start the environment.\n"
        "2) Read the problem statement returned by env_reset.\n"
        "3) Use env_step(command='...') to explore the codebase, understand the issue, "
        "and implement a fix.\n"
        "4) When your fix is complete, call env_step(command='submit').\n\n"
        f"## Instance\n"
        f"- ID: {instance_id}\n"
        f"- Repo: {repo}\n"
        f"- Version: {version}\n\n"
        "## Problem Statement\n"
        f"<problem>\n{problem}\n</problem>\n"
    )


def _extract_last_step_result(trace: Any) -> dict[str, Any]:
    """Find the last env_step submission in the trace.

    The ``result_preview`` stored in the trace is truncated to 500 chars,
    which is often too short for a SWE-Bench submit result (the full patch
    plus ``instance_id`` are at the end and get cut off).  So we:

    1. Detect submission by checking the tool call's **args** (``command == "submit"``).
    2. Recover ``instance_id`` from the preceding ``env_reset`` call's args when
       the JSON is truncated.
    """
    tool_log = getattr(trace, "tool_calls_log", []) or []

    for tc in reversed(tool_log):
        if tc.get("tool") != "env_step":
            continue

        args = tc.get("args", {})
        is_submit = isinstance(args, dict) and args.get("command", "").strip().lower() == "submit"

        try:
            data = json.loads(tc.get("result_preview", "{}"))
        except Exception:
            data = {}

        if is_submit:
            data.setdefault("done", True)
            data.setdefault("submission", "(present but truncated in trace)")
            if not data.get("instance_id"):
                data["instance_id"] = _recover_instance_id(tool_log)
            return data

        if data.get("done"):
            if not data.get("instance_id"):
                data["instance_id"] = _recover_instance_id(tool_log)
            return data

    return {}


def _recover_instance_id(tool_log: list[dict]) -> str:
    """Walk backward through tool_calls_log to find instance_id from env_reset args."""
    for tc in reversed(tool_log):
        if tc.get("tool") == "env_reset":
            args = tc.get("args", {})
            if isinstance(args, dict) and args.get("instance_id"):
                return args["instance_id"]
    # Last resort: check _LAST_SUBMISSIONS for the most recent key.
    from .env import _LAST_SUBMISSIONS
    if _LAST_SUBMISSIONS:
        return next(reversed(_LAST_SUBMISSIONS))
    return ""


# Cache key: (instance_id, sha256(patch)[:16]).  Keyed by patch content so
# multi-attempt callers (Reflexion, eval-retry, ...) that produce a *different*
# patch for the same instance still get a fresh harness run, while a duplicate
# (instance_id, patch) pair within the same process re-uses the cached result.
_eval_cache: dict[tuple[str, str], dict[str, Any]] = {}


def _patch_cache_key(instance_id: str, patch: str) -> tuple[str, str]:
    digest = hashlib.sha256(patch.encode("utf-8", errors="replace")).hexdigest()[:16]
    return (instance_id, digest)


def _evaluate_patch(instance_id: str, subset: str, split: str) -> dict[str, Any] | None:
    """Run the SWE-Bench harness on the last submitted patch, if evaluation is enabled.

    Returns the evaluator result dict, or None if evaluation is disabled or
    no patch is available.  Cached by ``(instance_id, sha256(patch)[:16])`` so
    the harness is invoked once per *unique* (instance, patch) pair within a
    process — repeats are deduped, but a different patch for the same instance
    triggers a fresh evaluation (required for Reflexion-style retry loops).
    """
    from .evaluator import evaluate_single_patch, is_evaluation_enabled
    from .env import _LAST_SUBMISSIONS

    if not is_evaluation_enabled():
        return None

    patch = _LAST_SUBMISSIONS.get(instance_id)
    if not patch or not patch.strip():
        return None

    cache_key = _patch_cache_key(instance_id, patch)
    if cache_key in _eval_cache:
        return _eval_cache[cache_key]

    result = evaluate_single_patch(instance_id, patch, subset=subset, split=split)
    _eval_cache[cache_key] = result
    return result


def resolve_swebench(task_str: str) -> Any:
    """Return a ``RuntimeTaskHandler`` for ``swebench`` / ``swebench:<subset>``, or ``None``."""
    from ..runtime import RuntimeTaskHandler

    raw = (task_str or "").strip().lower()
    if raw != "swebench" and not raw.startswith("swebench:"):
        return None

    subset = os.getenv("SWEBENCH_SUBSET", "lite")
    if raw.startswith("swebench:"):
        subset = raw.split(":", 1)[1].strip() or "lite"

    split = os.getenv("SWEBENCH_SPLIT", "test")

    _instance_cache: dict[int, dict[str, Any]] = {}

    def _get_instance(ep: int) -> dict[str, Any]:
        if ep not in _instance_cache:
            _instance_cache[ep] = _load_instance(subset, split, ep - 1)
        return _instance_cache[ep]

    def build_episode_task(ep: int) -> str:
        return build_episode_prompt(_get_instance(ep), subset, split)

    def extract_outcome(trace: Any) -> float | None:
        """Scoring: 0.0 = no patch, 0.1 = has patch (not verified), 1.0 = resolved."""
        data = _extract_last_step_result(trace)
        if not data or not data.get("done"):
            return 0.0

        instance_id = data.get("instance_id", "")
        if not instance_id:
            return 0.0

        from .env import _LAST_SUBMISSIONS
        patch = _LAST_SUBMISSIONS.get(instance_id, "")
        if not patch.strip():
            return 0.0

        eval_result = _evaluate_patch(instance_id, subset, split)
        if eval_result is not None:
            resolved = eval_result.get("resolved", False)
            detail = eval_result.get("detail", "")
            logger.info("SWE-Bench eval: %s → resolved=%s (%s)", instance_id, resolved, detail)
            return 1.0 if resolved else 0.1

        # Fallback: harness disabled or unavailable — patch exists but unverified.
        return 0.1

    def score_trace(trace: Any) -> float:
        return float(extract_outcome(trace) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "SWE-Bench: no submission detected (score=0.0)"
        instance_id = data.get("instance_id", "?")

        from .env import _LAST_SUBMISSIONS
        patch = _LAST_SUBMISSIONS.get(instance_id, "")
        patch_len = len(patch)

        if not patch.strip():
            return f"SWE-Bench: instance={instance_id} empty patch (score=0.0)"

        eval_result = _evaluate_patch(instance_id, subset, split)
        if eval_result is not None:
            resolved = eval_result.get("resolved", False)
            detail = eval_result.get("detail", "")
            score = 1.0 if resolved else 0.1
            return (
                f"SWE-Bench: instance={instance_id} patch_chars={patch_len} "
                f"resolved={resolved} ({detail}) score={score}"
            )
        return f"SWE-Bench: instance={instance_id} patch_chars={patch_len} (eval disabled) score=0.1"

    def build_evidence(trace: Any) -> list[str]:
        """Build rich evidence strings from the evaluation result for reflection."""
        data = _extract_last_step_result(trace)
        if not data or not data.get("done"):
            return ["swebench_submission=none (agent did not call submit)"]

        instance_id = data.get("instance_id", "")
        if not instance_id:
            return ["swebench_submission=unknown_instance"]

        from .env import _LAST_SUBMISSIONS
        patch = _LAST_SUBMISSIONS.get(instance_id, "")
        evidence: list[str] = []

        if not patch.strip():
            evidence.append("swebench_patch=empty (git diff produced no output)")
            return evidence

        patch_lines = patch.strip().splitlines()
        files_changed = [
            ln.split(" b/")[-1] for ln in patch_lines if ln.startswith("diff --git")
        ]
        evidence.append(f"swebench_patch_lines={len(patch_lines)}")
        evidence.append(f"swebench_files_changed={files_changed}")

        eval_result = _evaluate_patch(instance_id, subset, split)
        if eval_result is None:
            evidence.append("swebench_harness=disabled")
            return evidence

        resolved = eval_result.get("resolved", False)
        detail = eval_result.get("detail", "")
        evidence.append(f"swebench_resolved={resolved}")
        evidence.append(f"swebench_eval_detail={detail}")

        ts = eval_result.get("test_summary", {})
        if ts:
            if ts.get("patch_applied") is not None:
                evidence.append(f"swebench_patch_applied={ts['patch_applied']}")
            failing = ts.get("tests_needed_to_pass", [])
            if failing:
                evidence.append(f"swebench_tests_still_failing={failing}")
            passing = ts.get("tests_now_passing", [])
            if passing:
                evidence.append(f"swebench_tests_now_passing={passing}")
            regressions = ts.get("regressions", [])
            if regressions:
                evidence.append(f"swebench_regressions={regressions}")

        return evidence

    return RuntimeTaskHandler(
        name="swebench",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
        build_validation_tasks=None,
        score_trace=score_trace,
        build_evidence=build_evidence,
    )


def _summarize_harness_output(harness_output: str) -> str:
    """Extract the most informative lines from harness stdout/stderr.

    Filters out noise (httpx logs, progress bars, frozen runpy warnings)
    and keeps only actionable lines: resolution stats, test results, errors.
    """
    noise_prefixes = ("2026-", "2025-", "2024-", "Evaluation:", "<frozen runpy>")
    noise_substrings = ("httpx", "hf-mirror", "huggingface", "s3.amazonaws")

    lines = harness_output.splitlines()
    clean: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        if any(stripped.startswith(p) for p in noise_prefixes):
            continue
        if any(ns in stripped for ns in noise_substrings):
            continue
        clean.append(stripped)

    if not clean:
        return ""
    return " | ".join(clean[:15])


__all__ = ["build_episode_prompt", "resolve_swebench"]
