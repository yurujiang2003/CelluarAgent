"""SWE-Bench single-instance evaluation via the official harness.

Wraps ``swebench.harness.run_evaluation`` as a subprocess call so that
the runtime can get a real resolved/not-resolved signal after each episode.

Artifacts (patch, preds, harness logs) are persisted under
``SWEBENCH_ARTIFACTS_DIR`` (default ``environment/tasks/swebench/artifacts/``) for debugging.

Set ``SWEBENCH_EVALUATE=0`` to skip harness evaluation (falls back to
patch-exists heuristic).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .docker_utils import DATASET_MAPPING

logger = logging.getLogger(__name__)

_EVAL_TIMEOUT = int(os.getenv("SWEBENCH_EVAL_TIMEOUT", "900"))
_PACKAGE_DIR = Path(__file__).resolve().parent
_DEFAULT_ARTIFACTS_DIR = _PACKAGE_DIR / "artifacts"


def _artifacts_dir() -> Path:
    return Path(os.getenv("SWEBENCH_ARTIFACTS_DIR", str(_DEFAULT_ARTIFACTS_DIR)))


def is_evaluation_enabled() -> bool:
    return os.getenv("SWEBENCH_EVALUATE", "1").strip().lower() not in {"0", "false", "no"}


def _resolve_eval_split(instance_id: str, subset: str, caller_split: str) -> str:
    """Determine the correct split for the harness.

    The SWE-Bench harness loads the dataset from HuggingFace and checks that
    the instance_id exists in the requested split.  The ``dev`` split of most
    subsets is tiny (e.g. Lite has only 23 instances) while the bulk of
    instances live in ``test``.  When the caller's split doesn't contain
    the instance, fall back to ``test``.
    """
    eval_split = os.getenv("SWEBENCH_EVAL_SPLIT", "").strip()
    if eval_split:
        return eval_split

    if caller_split == "test":
        return "test"

    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
        dataset_path = DATASET_MAPPING.get(subset, subset)
        ds = load_dataset(dataset_path, split=caller_split)
        ids = {row["instance_id"] for row in ds}
        if instance_id in ids:
            return caller_split
    except Exception:
        pass

    return "test"


def evaluate_single_patch(
    instance_id: str,
    model_patch: str,
    subset: str = "lite",
    split: str = "dev",
) -> dict[str, Any]:
    """Run the SWE-Bench harness on a single (instance_id, patch) pair.

    Returns a dict with at least ``resolved``, ``instance_id``, ``detail``,
    and ``harness_output`` (stdout+stderr from the harness, for reflection).
    Artifacts are saved to ``<artifacts_dir>/<instance_id>/``.
    """
    if not model_patch or not model_patch.strip():
        return _build_result(instance_id, resolved=False, detail="empty patch")

    dataset_name = DATASET_MAPPING.get(subset, subset)
    split = _resolve_eval_split(instance_id, subset, split)
    run_id = f"agent_evolve_eval_{instance_id}"

    inst_dir = _artifacts_dir() / instance_id
    inst_dir.mkdir(parents=True, exist_ok=True)

    # Persist the patch
    (inst_dir / "patch.diff").write_text(model_patch)

    preds_path = inst_dir / "preds.jsonl"
    preds_path.write_text(
        json.dumps({
            "instance_id": instance_id,
            "model_name_or_path": "agent-evolve",
            "model_patch": model_patch,
        }) + "\n"
    )

    cache_level = os.getenv("SWEBENCH_EVAL_CACHE_LEVEL", "instance")
    tmp_work = Path(tempfile.mkdtemp(prefix="swebench_eval_"))

    try:
        cmd = [
            sys.executable, "-m", "swebench.harness.run_evaluation",
            "--dataset_name", dataset_name,
            "--split", split,
            "--predictions_path", str(preds_path),
            "--instance_ids", instance_id,
            "--max_workers", "1",
            "--run_id", run_id,
            "--cache_level", cache_level,
        ]

        print(f"  [Eval] Running SWE-Bench harness for {instance_id} (this may take a few minutes) ...")
        logger.info("Running SWE-Bench evaluation for %s ...", instance_id)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_EVAL_TIMEOUT,
            cwd=str(tmp_work),
        )

        harness_output = (result.stdout or "") + "\n" + (result.stderr or "")

        resolved = _parse_resolution(
            instance_id=instance_id,
            stdout=result.stdout,
            stderr=result.stderr,
            returncode=result.returncode,
            work_dir=tmp_work,
            run_id=run_id,
        )

        detail = "harness passed" if resolved else "harness failed"
        if result.returncode != 0:
            detail += f" (exit {result.returncode})"

        print(f"  [Eval] Done: resolved={resolved} ({detail})")

        # Extract structured test results from harness report.json
        test_summary = _extract_test_summary(tmp_work, run_id, instance_id)

        eval_result = _build_result(
            instance_id, resolved=resolved, detail=detail,
            harness_output=harness_output,
            test_summary=test_summary,
        )
        _save_eval_result(inst_dir, eval_result, harness_output)

        # Copy harness report files to artifacts dir
        for report in _find_report_files(tmp_work, run_id):
            dest = inst_dir / "harness_reports" / report.relative_to(tmp_work)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report, dest)

        logger.info("Evaluation result for %s: resolved=%s", instance_id, resolved)
        return eval_result

    except subprocess.TimeoutExpired:
        logger.warning("Evaluation timed out for %s after %ds", instance_id, _EVAL_TIMEOUT)
        r = _build_result(instance_id, resolved=False, detail="evaluation timeout")
        _save_eval_result(inst_dir, r, "")
        return r
    except FileNotFoundError:
        logger.warning("swebench package not found. Install with: pip install swebench")
        r = _build_result(instance_id, resolved=False, detail="swebench not installed")
        _save_eval_result(inst_dir, r, "")
        return r
    except Exception as exc:
        logger.warning("Evaluation failed for %s: %s", instance_id, exc)
        r = _build_result(instance_id, resolved=False, detail=str(exc))
        _save_eval_result(inst_dir, r, "")
        return r
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


# ---------------------------------------------------------------------------
# Result building & persistence
# ---------------------------------------------------------------------------

def _build_result(
    instance_id: str,
    *,
    resolved: bool,
    detail: str,
    harness_output: str = "",
    test_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "resolved": resolved,
        "instance_id": instance_id,
        "detail": detail,
        "test_summary": test_summary or {},
        "harness_output": _truncate(harness_output, 4000),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _save_eval_result(inst_dir: Path, result: dict, harness_output: str) -> None:
    (inst_dir / "eval_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    if harness_output.strip():
        (inst_dir / "harness_output.txt").write_text(harness_output)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n... ({len(text) - max_chars} chars truncated) ...\n" + text[-half:]


# ---------------------------------------------------------------------------
# Test summary extraction from report.json
# ---------------------------------------------------------------------------

def _extract_test_summary(work_dir: Path, run_id: str, instance_id: str) -> dict[str, Any]:
    """Parse the harness report.json to get structured test results."""
    for report_path in _find_report_files(work_dir, run_id):
        try:
            data = json.loads(report_path.read_text())
            inst_data = data.get(instance_id, data) if isinstance(data, dict) else {}
            if not isinstance(inst_data, dict) or "tests_status" not in inst_data:
                continue

            ts = inst_data["tests_status"]
            fail_to_pass = ts.get("FAIL_TO_PASS", {})
            pass_to_pass = ts.get("PASS_TO_PASS", {})

            return {
                "patch_applied": inst_data.get("patch_successfully_applied", False),
                "tests_needed_to_pass": fail_to_pass.get("failure", []),
                "tests_now_passing": fail_to_pass.get("success", []),
                "regressions": pass_to_pass.get("failure", []),
            }
        except Exception:
            continue
    return {}


# ---------------------------------------------------------------------------
# Resolution parsing
# ---------------------------------------------------------------------------

def _parse_resolution(
    *,
    instance_id: str,
    stdout: str,
    stderr: str,
    returncode: int,
    work_dir: Path,
    run_id: str,
) -> bool:
    """Try multiple strategies to determine if the instance was resolved."""
    combined = stdout + "\n" + stderr

    for line in combined.splitlines():
        stripped = line.strip().lower()
        if instance_id.lower() in stripped and "resolved" in stripped:
            if "not resolved" not in stripped and "unresolved" not in stripped:
                return True

    for report_path in _find_report_files(work_dir, run_id):
        try:
            data = json.loads(report_path.read_text())
            if _report_says_resolved(data, instance_id):
                return True
        except Exception:
            continue

    for line in combined.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            blob = json.loads(line)
            if _report_says_resolved(blob, instance_id):
                return True
        except Exception:
            continue

    return False


def _find_report_files(work_dir: Path, run_id: str) -> list[Path]:
    candidates: list[Path] = []
    for pattern in (
        f"{run_id}/*.json",
        f"{run_id}/**/*.json",
        "logs/**/*.json",
        "*.json",
    ):
        candidates.extend(work_dir.glob(pattern))
    return candidates


def _report_says_resolved(data: Any, instance_id: str) -> bool:
    if isinstance(data, dict):
        resolved_list = data.get("resolved", data.get("resolved_ids", []))
        if isinstance(resolved_list, list) and instance_id in resolved_list:
            return True
        if data.get("instance_id") == instance_id and data.get("resolved") is True:
            return True
        per_instance = data.get(instance_id, {})
        if isinstance(per_instance, dict) and per_instance.get("resolved") is True:
            return True
        if data.get("instances_resolved", 0) > 0 and data.get("total_instances", 0) == 1:
            return True
    return False
