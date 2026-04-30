"""Evaluator checks for seeded after-sales tasks (property-based)."""

from cwb.evaluation.shopping import evaluate_shopping
from cwb.tasks.schema import TaskConfig
from tests._spec_helpers import migrate_checks
from tests.task_audit import build_item, build_server_state


def _seeded_order(
    order_id: int,
    fulfillment_status: str,
    after_sales_requests: list[dict] | None = None,
) -> dict:
    return {
        "order_id": order_id,
        "items": [build_item({"product_id": 1, "quantity": 1})],
        "fulfillment_status": fulfillment_status,
        "after_sales_requests": after_sales_requests or [],
    }


def test_after_sales_evaluator_passes_for_matching_seeded_order_request():
    task = TaskConfig(
        task_id="shop_after_sales_eval_001",
        env="shopping",
        instruction="Request the correct after-sales flow.",
        start_url="/shopping/orders",
        eval_config={
            "checks": migrate_checks([
                {
                    "field": "order_matches_description",
                    "operator": "select_unique",
                    "value": {"fulfillment_status": "delivered"},
                },
                {"field": "target_order_fulfillment_status", "operator": "==", "value": "delivered"},
                {"field": "after_sales_request_count", "operator": "==", "value": 1},
                {"field": "after_sales_request_type", "operator": "==", "value": "refund"},
                {"field": "after_sales_request_reason", "operator": "==", "value": "damaged"},
                {
                    "field": "after_sales_request_items_matching",
                    "operator": "all_match",
                    "value": {"category_any": ["wireless_earbuds"]},
                },
                {"field": "after_sales_request_status", "operator": "==", "value": "submitted"},
            ])
        },
    )
    server_state = {
        "last_order": None,
        "order_history": [
            _seeded_order(
                7,
                "delivered",
                after_sales_requests=[
                    {
                        "type": "refund",
                        "reason_code": "damaged",
                            "item_product_ids": [1],
                        "status": "submitted",
                    }
                ],
            )
        ],
    }

    result = evaluate_shopping(task, server_state)

    assert result.correct is True, result.details
    assert result.terminal is False
    assert result.score == 1.0


def test_after_sales_evaluator_fails_when_no_matching_order():
    task = TaskConfig(
        task_id="shop_after_sales_eval_002",
        env="shopping",
        instruction="Request the correct after-sales flow.",
        start_url="/shopping/orders",
        eval_config={
            "checks": migrate_checks([
                {
                    "field": "order_matches_description",
                    "operator": "select_unique",
                    "value": {"fulfillment_status": "delivered"},
                },
                {"field": "after_sales_request_count", "operator": "==", "value": 1},
            ])
        },
    )

    result = evaluate_shopping(task, {"last_order": None, "order_history": []})

    assert result.correct is False
    assert result.terminal is True


def test_mixed_purchase_and_after_sales_checks_use_last_order_and_target_order_separately():
    task = TaskConfig(
        task_id="shop_after_sales_eval_003",
        env="shopping",
        instruction="Handle after-sales and buy a replacement.",
        start_url="/shopping/orders",
        eval_config={
            "checks": migrate_checks([
                {
                    "field": "order_contains_product_matching",
                    "operator": "all_match",
                    "value": {"category": "wireless_earbuds"},
                },
                {
                    "field": "order_matches_description",
                    "operator": "select_unique",
                    "value": {"fulfillment_status": "delivered"},
                },
                {"field": "after_sales_request_type", "operator": "==", "value": "refund"},
                {"field": "after_sales_request_reason", "operator": "==", "value": "damaged"},
            ])
        },
    )
    server_state = build_server_state({"items": [{"product_id": 1, "quantity": 1}]})
    server_state["order_history"] = [
        _seeded_order(
            1,
            "delivered",
            after_sales_requests=[
                {
                    "type": "refund",
                    "reason_code": "damaged",
                    "item_product_ids": [1],
                    "status": "submitted",
                }
            ],
        )
    ]

    result = evaluate_shopping(task, server_state)

    assert result.correct is True, result.details
    assert result.terminal is False
    assert result.score == 1.0
