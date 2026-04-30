"""Snapshot regression guard for the shopping evaluator.

Phase 0 baseline (``tests/fixtures/shopping_eval_snapshots.json``) captures
``correct``/``binary_reward``/``fractional_reward``/``details`` for every
valid/invalid example in the 30-task pack as produced by the legacy engine.

Phases 2/3/4/6 must not change any of these outputs unless the deviation is
declared in ``tests/fixtures/snapshot_allowed_drifts.yaml`` with a rationale
and a phase tag.

When the evaluator is rewritten to the ontology rule engine, this test
remains the primary behavioral guard. Pre-existing bugs we intentionally fix
(e.g., non-stackable coupons picking the first instead of the best) must be
listed here, not silently adopted.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "shopping_eval_snapshots.json"
DRIFT_PATH = ROOT / "tests" / "fixtures" / "snapshot_allowed_drifts.yaml"


FIELDS_TO_COMPARE = (
    "correct",
    "terminal",
    "binary_reward",
    "fractional_reward",
    "matched_points",
    "total_points",
    "details",
)


@pytest.fixture(scope="module")
def baseline() -> dict:
    assert FIXTURE_PATH.exists(), (
        "Snapshot baseline missing; regenerate with "
        "`python scripts/build_snapshot_baseline.py`."
    )
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def allowed_drifts() -> dict[tuple[str, str, str], set[str]]:
    if not DRIFT_PATH.exists():
        return {}
    raw = yaml.safe_load(DRIFT_PATH.read_text(encoding="utf-8")) or {}
    mapping: dict[tuple[str, str, str], set[str]] = {}
    for entry in raw.get("drifts", []) or []:
        key = (entry["task_id"], entry["kind"], entry["example_name"])
        mapping.setdefault(key, set()).update(entry.get("fields", []) or [])
    return mapping


def _current_snapshot() -> dict:
    from cwb.evaluation.shopping import evaluate_shopping, compute_reward_score
    from tests.task_audit import RAW_TASKS_BY_ID, TASK_REGISTRY, build_server_state

    out: dict[str, dict] = {}
    for task_id, task in RAW_TASKS_BY_ID.items():
        audit = task.get("_audit", {}) or {}
        task_cfg = TASK_REGISTRY.get(task_id)
        row = {"valid": [], "invalid": []}
        for ex in audit.get("valid_examples", []) or []:
            result = evaluate_shopping(task_cfg, build_server_state(ex, variant=task_cfg.variant))
            row["valid"].append(_materialise(ex, result, compute_reward_score))
        for ex in audit.get("invalid_examples", []) or []:
            result = evaluate_shopping(task_cfg, build_server_state(ex, variant=task_cfg.variant))
            row["invalid"].append(_materialise(ex, result, compute_reward_score))
        out[task_id] = row
    return out


def _materialise(example: dict, result, compute_reward_score) -> dict:
    fractional = compute_reward_score(
        "fractional",
        matched_points=result.matched_points,
        total_points=result.total_points,
        correct=result.correct,
    )
    return {
        "name": example.get("name", "?"),
        "correct": bool(result.correct),
        "terminal": bool(result.terminal),
        "binary_reward": float(result.score),
        "fractional_reward": float(fractional),
        "matched_points": int(result.matched_points),
        "total_points": int(result.total_points),
        "details": result.details,
    }


def _eq(value: Any, expected: Any) -> bool:
    if isinstance(value, float) and isinstance(expected, float):
        return math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)
    return value == expected


def test_snapshot_structure_has_every_task(baseline):
    assert baseline["schema_version"] == 1
    assert isinstance(baseline["tasks"], dict)


def test_snapshot_regression(baseline, allowed_drifts):
    current = _current_snapshot()
    mismatches: list[str] = []

    for task_id, baseline_row in baseline["tasks"].items():
        current_row = current.get(task_id)
        assert current_row is not None, f"Task {task_id} missing from current snapshot"
        for kind in ("valid", "invalid"):
            baseline_examples = {e["name"]: e for e in baseline_row[kind]}
            current_examples = {e["name"]: e for e in current_row[kind]}
            assert baseline_examples.keys() == current_examples.keys(), (
                f"{task_id}/{kind}: example name set drifted from baseline. "
                f"baseline={sorted(baseline_examples)} current={sorted(current_examples)}"
            )
            for name, baseline_ex in baseline_examples.items():
                current_ex = current_examples[name]
                allowed = allowed_drifts.get((task_id, kind, name), set())
                for field in FIELDS_TO_COMPARE:
                    baseline_val = baseline_ex.get(field)
                    current_val = current_ex.get(field)
                    if _eq(current_val, baseline_val):
                        continue
                    if field in allowed:
                        continue
                    mismatches.append(
                        f"{task_id}/{kind}/{name}/{field}: "
                        f"baseline={baseline_val!r} current={current_val!r}"
                    )

    if mismatches:
        formatted = "\n  ".join(mismatches)
        pytest.fail(
            "Snapshot regression detected. Either (a) revert the change, "
            "(b) regenerate the baseline only if the change is planned and "
            "reviewed, or (c) add an entry to tests/fixtures/snapshot_allowed_drifts.yaml.\n\n"
            f"Mismatches:\n  {formatted}"
        )
