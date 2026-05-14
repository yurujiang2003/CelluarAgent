"""Targeted evaluator checks for shopping task operators."""

from cwb.evaluation.shopping import evaluate_shopping
from cwb.tasks.schema import TaskConfig
from tests._spec_helpers import migrate_checks
from tests.task_audit import build_server_state


def _spec_description_task(spec_label: str) -> TaskConfig:
    """Task that requires the ordered item to have a specific spec label via
    the property-based ``order_contains_product_matching`` field."""
    return TaskConfig(
        task_id="shopping_spec_operator_test",
        env="shopping",
        instruction="Pick the correct spec.",
        start_url="/shopping/",
        eval_config={
            "type": "order_check",
            "checks": migrate_checks([
                {
                    "field": "order_contains_product_matching",
                    "operator": "all_match",
                    "value": {"spec_label": spec_label},
                    "must_pass": True,
                }
            ]),
        },
    )


def test_product_spec_contains_check_accepts_matching_variant():
    result = evaluate_shopping(
        _spec_description_task("Standard"),
        build_server_state(
            {
                "items": [
                    {
                        "product_id": 1,
                        "spec_label": "Standard",
                        "quantity": 1,
                    }
                ]
            }
        ),
    )

    assert result.correct is True, result.details


def test_product_spec_contains_check_rejects_wrong_variant():
    result = evaluate_shopping(
        _spec_description_task("Standard"),
        build_server_state(
            {
                "items": [
                    {
                        "product_id": 1,
                        "spec_label": "ANC Pro",
                        "quantity": 1,
                    }
                ]
            }
        ),
    )

    assert result.correct is False
    assert "spec_label" in result.details
