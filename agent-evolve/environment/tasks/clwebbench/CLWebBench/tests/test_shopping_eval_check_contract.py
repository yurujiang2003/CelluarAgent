"""Ensure every shopping task uses only supported (field, operator) pairs."""

from __future__ import annotations

import pytest

from cwb.evaluation.shopping import evaluate_shopping
from cwb.evaluation.shopping_check_contract import validate_shopping_eval_checks
from cwb.tasks.schema import TaskConfig

from .task_audit import RAW_TASKS


@pytest.mark.parametrize(
    "raw_task",
    [t for t in RAW_TASKS if t.get("env") == "shopping"],
    ids=lambda t: t["task_id"],
)
def test_shopping_task_checks_use_allowed_operators(raw_task: dict):
    errors = validate_shopping_eval_checks(raw_task.get("eval_config", {}).get("checks", []))
    assert not errors, f"{raw_task['task_id']}: " + "; ".join(errors)


def test_unknown_operator_is_rejected_at_eval_time():
    task = TaskConfig(
        task_id="contract_smoke",
        env="shopping",
        instruction="smoke",
        start_url="/shopping/",
        eval_config={
            "checks": [
                {
                    "namespace": "order",
                    "predicate": "category_totally_invalid_op",
                    "params": {"value": "x"},
                },
            ],
        },
    )
    result = evaluate_shopping(
        task,
        {
            "last_order": {
                "items": [{"name": "P", "category": "x", "product_id": 1, "quantity": 1, "shop_id": 1}],
                "final_price": 1.0,
            },
            "cart": [],
            "wishlist": [],
            "order_history": [],
            "claimed_coupons": [],
            "followed_shops": [],
            "member_shops": [],
        },
    )
    assert result.correct is False
    assert "Invalid eval_config.checks" in result.details
    assert "totally_invalid_op" in result.details


def test_unknown_field_is_rejected_at_eval_time():
    task = TaskConfig(
        task_id="contract_smoke_field",
        env="shopping",
        instruction="smoke",
        start_url="/shopping/",
        eval_config={
            "checks": [
                {"namespace": "order", "predicate": "not_a_real_field_eq", "params": {"value": 1}},
            ],
        },
    )
    result = evaluate_shopping(
        task,
        {
            "last_order": {
                "items": [{"name": "P", "category": "x", "product_id": 1, "quantity": 1, "shop_id": 1}],
                "final_price": 1.0,
            },
            "cart": [],
            "wishlist": [],
            "order_history": [],
            "claimed_coupons": [],
            "followed_shops": [],
            "member_shops": [],
        },
    )
    assert result.correct is False
    assert "unknown predicate" in result.details
