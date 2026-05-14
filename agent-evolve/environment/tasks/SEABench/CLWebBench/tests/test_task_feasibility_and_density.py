"""Feasibility / density guardrails for generated shopping purchase tasks."""

from __future__ import annotations

import pytest

from cwb.evaluation.shopping_density import PURCHASE_AUDIT_ROLES, audit_task_solution_density
from tests.task_audit import RAW_TASKS_BY_ID


PURCHASE_TASK_IDS = [
    task_id
    for task_id, raw_task in RAW_TASKS_BY_ID.items()
    if raw_task.get("_audit", {}).get("task_role") in PURCHASE_AUDIT_ROLES
]

MIN_PRICE_TASK_IDS = [
    task_id
    for task_id in PURCHASE_TASK_IDS
    if RAW_TASKS_BY_ID[task_id].get("_audit", {}).get("price_goal", "").startswith("min_final_price")
]


@pytest.mark.parametrize("task_id", PURCHASE_TASK_IDS)
def test_purchase_tasks_have_at_least_one_runtime_feasible_solution(task_id: str):
    audit = audit_task_solution_density(RAW_TASKS_BY_ID[task_id])

    assert audit.candidate_pool_size >= 1
    assert audit.search_space_size >= 1
    assert audit.feasible_count >= 1
    assert audit.band_status in {"ok", "tight", "loose"}


@pytest.mark.parametrize("task_id", MIN_PRICE_TASK_IDS)
def test_min_price_tasks_have_explicit_objective_and_small_optimal_set(task_id: str):
    audit = audit_task_solution_density(RAW_TASKS_BY_ID[task_id])

    assert audit.objective_status == "ok"
    assert audit.optimal_solution_count is not None
    assert 1 <= audit.optimal_solution_count <= 2
