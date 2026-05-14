"""Contract tests for the shopping requirement/check traceability matrix."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "data" / "tasks" / "shopping_tasks.yaml"
MATRIX_PATH = ROOT / "data" / "tasks" / "coverage_matrix.yaml"


def _load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    return _load_yaml(TASKS_PATH)


@pytest.fixture(scope="module")
def matrix() -> list[dict]:
    assert MATRIX_PATH.exists(), (
        "coverage_matrix.yaml missing; regenerate with "
        "`python scripts/build_coverage_matrix.py`."
    )
    return _load_yaml(MATRIX_PATH)


@pytest.fixture(scope="module")
def tasks_by_id(tasks) -> dict[str, dict]:
    return {t["task_id"]: t for t in tasks}


@pytest.fixture(scope="module")
def matrix_by_id(matrix) -> dict[str, dict]:
    return {row["task_id"]: row for row in matrix}


def test_matrix_covers_every_task(tasks, matrix):
    task_ids = {t["task_id"] for t in tasks}
    matrix_ids = {row["task_id"] for row in matrix}
    assert matrix_ids == task_ids


def test_check_map_mirrors_eval_config(tasks_by_id, matrix_by_id):
    for task_id, row in matrix_by_id.items():
        checks = tasks_by_id[task_id].get("eval_config", {}).get("checks", []) or []
        assert len(row["check_map"]) == len(checks), task_id
        for mc, check in zip(row["check_map"], checks, strict=True):
            if "logical" in check:
                assert mc["namespace"] == "logical", task_id
                assert mc["spec_predicate"] == check["logical"], task_id
            else:
                assert mc["namespace"] == check["namespace"], task_id
                assert mc["spec_predicate"] == check["predicate"], task_id
            assert bool(mc["must_pass"]) == bool(check.get("must_pass", False)), task_id


def test_every_requirement_has_check_coverage(matrix_by_id):
    for task_id, row in matrix_by_id.items():
        property_ids = {mc["propertyspec_id"] for mc in row["check_map"]}
        for requirement in row["requirements"]:
            assert requirement["covered_by"], (
                f"{task_id}/{requirement['id']}: requirement has no covered PropertySpecs"
            )
            assert set(requirement["covered_by"]).issubset(property_ids), (
                f"{task_id}/{requirement['id']}: requirement references unknown PropertySpecs"
            )


def test_no_orphan_property_specs(matrix_by_id):
    for task_id, row in matrix_by_id.items():
        property_ids = {mc["propertyspec_id"] for mc in row["check_map"]}
        covered = {
            pid
            for requirement in row["requirements"]
            for pid in requirement.get("covered_by") or []
        }
        assert covered == property_ids, (
            f"{task_id}: uncovered PropertySpecs {sorted(property_ids - covered)}"
        )


def test_must_pass_on_purchase_tasks(matrix_by_id):
    purchase_families = {
        "constraint_grounded_purchase",
        "basket_and_voucher_optimization",
        "compatibility_and_substitute_purchase",
    }
    for task_id, row in matrix_by_id.items():
        if row["family"] not in purchase_families:
            continue
        must_pass_checks = [
            mc
            for mc in row["check_map"]
            if mc["must_pass"] and mc.get("namespace") == "order"
        ]
        assert must_pass_checks, (
            f"{task_id}: purchase-family task has no must_pass order check"
        )


def test_matrix_is_json_serializable(matrix):
    json.dumps(matrix)
