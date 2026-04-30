"""Evaluator coverage for stateful shopping task fields (property-based)."""

import pytest

from cwb.evaluation.shopping import evaluate_shopping
from cwb.tasks.schema import TaskConfig
from tests._spec_helpers import migrate_checks
from tests.task_audit import PRODUCTS, build_server_state


pytestmark = pytest.mark.skipif(
    len(PRODUCTS) <= 3,
    reason="stateful evaluator examples require the fuller shopping catalog",
)


def _task(checks: list[dict]) -> TaskConfig:
    return TaskConfig(
        task_id="shopping_stateful_eval_test",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={"type": "order_check", "checks": migrate_checks(checks)},
    )


def test_cart_and_wishlist_state_checks_pass_for_matching_state():
    task = _task(
        [
            {"field": "cart_items_count", "operator": "==", "value": 2},
            {"field": "cart_selected_items_count", "operator": "==", "value": 1},
                {
                    "field": "cart_selected_contains_product_matching",
                    "operator": "exists",
                    "value": {"category": "kitchen_appliances"},
                },
                {
                    "field": "cart_contains_product_matching",
                    "operator": "exists",
                    "value": {"spec_label": "ANC Pro"},
                },
            {"field": "wishlist_items_count", "operator": "==", "value": 1},
            {
                "field": "wishlist_contains_product_matching",
                "operator": "exists",
                "value": {"category_any": ["skincare", "wireless_earbuds", "phone_accessories", "kitchen_appliances"]},
            },
        ]
    )
    state = build_server_state(
        {
            "cart_items": [
                {"product_id": 20, "quantity": 1, "selected": True},
                {"product_id": 1, "spec_label": "ANC Pro", "quantity": 1, "selected": False},
            ],
            "wishlist_items": [{"product_id": 23}],
        }
    )

    result = evaluate_shopping(task, state)

    assert result.correct is True, result.details
    assert result.terminal is False


def test_order_history_and_checkout_mode_checks_work_together():
    task = _task(
        [
            {"field": "order_history_count", "operator": "==", "value": 2},
            {"field": "last_order_checkout_mode", "operator": "==", "value": "buy_now"},
        ]
    )
    state = build_server_state(
        {
            "order_history": [
                {
                    "order_id": 1,
                    "items": [{"product_id": 4, "quantity": 1}],
                    "fulfillment_status": "delivered",
                },
                {
                    "order_id": 2,
                    "items": [{"product_id": 34, "quantity": 1}],
                    "fulfillment_status": "awaiting_shipment",
                    "checkout_mode": "buy_now",
                },
            ],
            "last_order": {
                "order_id": 2,
                "items": [{"product_id": 34, "quantity": 1}],
                "fulfillment_status": "awaiting_shipment",
                "checkout_mode": "buy_now",
            },
        }
    )

    result = evaluate_shopping(task, state)

    assert result.correct is True, result.details


def test_product_comparison_attributes_support_numeric_and_set_constraints():
    task = _task(
        [
            {"field": "category", "operator": "all_equal", "value": "phone_accessories"},
            {"field": "product_feature_tags", "operator": "contains_any", "value": ["portable"]},
            {
                "field": "product_comparison_attributes",
                "operator": "all_satisfy",
                "value": [
                    {"attribute": "output_watts", "operator": ">=", "value": 45},
                    {"attribute": "usb_c_ports", "operator": ">=", "value": 2},
                ],
            },
        ]
    )

    result = evaluate_shopping(task, build_server_state({"items": [{"product_id": 11, "quantity": 1}]}))

    assert result.correct is True, result.details


def test_product_compatibility_tags_fail_for_mismatched_add_on():
    task = _task(
        [
            {"field": "items_count", "operator": "==", "value": 2},
            {
                "field": "order_contains_product_matching",
                "operator": "all_match",
                "value": {"compatibility_tags_all": ["smartnest_local_bridge"]},
            },
            {
                "field": "product_comparison_attributes",
                "operator": "contains_match",
                "value": {"attribute": "accessory_type", "operator": "==", "value": "ethernet_adapter"},
            },
        ]
    )

    result = evaluate_shopping(
        task,
        build_server_state({"items": [{"product_id": 20, "quantity": 1}, {"product_id": 22, "quantity": 1}]}),
    )

    assert result.correct is False
