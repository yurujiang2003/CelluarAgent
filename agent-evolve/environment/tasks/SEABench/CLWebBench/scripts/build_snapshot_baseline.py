"""Freeze the current shopping evaluator's behavior for the 30-task pack.

Phase 0 baseline: capture ``(correct, binary_reward, fractional_reward,
reason)`` for every ``valid_example`` and ``invalid_example`` in
``data/tasks/shopping_tasks.yaml`` using the **legacy** evaluator code
path. Phases 2/3/4/6 must hit the same outputs, or else declare the
deviation in ``tests/fixtures/snapshot_allowed_drifts.yaml`` with a
rationale.

Run: ``python scripts/build_snapshot_baseline.py`` from the CLWebBench root.
Output: ``tests/fixtures/shopping_eval_snapshots.json``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "tests" / "fixtures" / "shopping_eval_snapshots.json"
sys.path.insert(0, str(ROOT))

from cwb.evaluation.shopping import evaluate_shopping, compute_reward_score  # noqa: E402
from tests.task_audit import (  # noqa: E402
    RAW_TASKS_BY_ID,
    TASK_REGISTRY,
    build_server_state,
)


def _evaluate(task_id: str, example: dict) -> dict:
    task = TASK_REGISTRY.get(task_id)
    state = build_server_state(example, variant=task.variant)
    result = evaluate_shopping(task, state, reward_mode="binary")
    fractional = compute_reward_score(
        "fractional",
        matched_points=result.matched_points,
        total_points=result.total_points,
        correct=result.correct,
    )
    return {
        "correct": bool(result.correct),
        "terminal": bool(result.terminal),
        "binary_reward": float(result.score),
        "fractional_reward": float(fractional),
        "matched_points": int(result.matched_points),
        "total_points": int(result.total_points),
        "details": result.details,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshots: dict[str, dict] = {}
    total_examples = 0
    for task_id, task in RAW_TASKS_BY_ID.items():
        audit = task.get("_audit", {}) or {}
        row = {"task_id": task_id, "valid": [], "invalid": []}
        for ex in audit.get("valid_examples", []) or []:
            row["valid"].append({
                "name": ex.get("name", "?"),
                "expected_correct": True,
                **_evaluate(task_id, ex),
            })
            total_examples += 1
        for ex in audit.get("invalid_examples", []) or []:
            row["invalid"].append({
                "name": ex.get("name", "?"),
                "expected_correct": False,
                "expected_reason_contains": ex.get("expected_reason_contains"),
                **_evaluate(task_id, ex),
            })
            total_examples += 1
        snapshots[task_id] = row

    payload = {
        "schema_version": 1,
        "note": (
            "Captured by scripts/build_snapshot_baseline.py using the legacy "
            "evaluator. Phases 2/3/4/6 must match these outputs unless the "
            "deviation is listed in tests/fixtures/snapshot_allowed_drifts.yaml."
        ),
        "tasks": snapshots,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    print(
        f"Wrote snapshots for {len(snapshots)} tasks / {total_examples} examples -> {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
