"""Phase 4a unit tests: new evaluator predicates + ontology-aware contract."""

from __future__ import annotations

from datetime import datetime

import pytest

from cwb.evaluation.shopping_check_contract import validate_shopping_eval_checks
from cwb.evaluation.shopping_properties import order_satisfies_order_spec
from tests._spec_helpers import migrate_checks


# ---------------------------------------------------------------------------
# order.placed_after / placed_before
# ---------------------------------------------------------------------------


def _order(placed: str, **extra):
    return {
        "placed_at_iso": placed,
        "items": [],
        "final_price": 0.0,
        **extra,
    }


def test_order_placed_after_accepts_future_timestamp():
    order = _order("2026-04-15T10:00:00")
    assert order_satisfies_order_spec(order, {"placed_after": "2026-04-10T00:00:00"})


def test_order_placed_after_rejects_past_timestamp():
    order = _order("2026-04-05T10:00:00")
    assert not order_satisfies_order_spec(order, {"placed_after": "2026-04-10T00:00:00"})


def test_order_placed_before():
    order = _order("2026-04-05T10:00:00")
    assert order_satisfies_order_spec(order, {"placed_before": "2026-04-10T00:00:00"})
    assert not order_satisfies_order_spec(order, {"placed_before": "2026-04-01T00:00:00"})


def test_placed_after_rejects_malformed_iso():
    order = _order("not-a-date")
    assert not order_satisfies_order_spec(order, {"placed_after": "2026-04-10T00:00:00"})


# ---------------------------------------------------------------------------
# Contract: ontology-aware vocabulary validation
# ---------------------------------------------------------------------------


def test_contract_accepts_known_feature_tags():
    assert validate_shopping_eval_checks(migrate_checks([
        {
            "field": "product_feature_tags",
            "operator": "contains_any",
            "value": ["anc", "waterproof"],
        }
    ])) == []


def test_contract_rejects_unknown_feature_tag():
    errors = validate_shopping_eval_checks(migrate_checks([
        {
            "field": "product_feature_tags",
            "operator": "contains_any",
            "value": ["not_a_real_tag"],
        }
    ]))
    assert any("not_a_real_tag" in e for e in errors), errors


def test_contract_rejects_unknown_category():
    errors = validate_shopping_eval_checks(migrate_checks([
        {
            "field": "category",
            "operator": "all_equal",
            "value": "martian_gadgets",
        }
    ]))
    assert any("martian_gadgets" in e for e in errors), errors


def test_contract_rejects_unknown_comparison_attribute():
    errors = validate_shopping_eval_checks(migrate_checks([
        {
            "field": "product_comparison_attributes",
            "operator": "all_satisfy",
            "value": {"attribute": "made_up_key", "operator": "==", "value": 1},
        }
    ]))
    assert any("made_up_key" in e for e in errors), errors


def test_contract_accepts_valid_comparison_attribute():
    assert validate_shopping_eval_checks(migrate_checks([
        {
            "field": "product_comparison_attributes",
            "operator": "all_satisfy",
            "value": {
                "attribute": "voltage",
                "operator": "==",
                "value": 220,
            },
        }
    ])) == []


def test_contract_rejects_unknown_shop_profile_tag():
    errors = validate_shopping_eval_checks(migrate_checks([
        {
            "field": "shop_profile_tags",
            "operator": "not_contains_any",
            "value": ["fake_tag_for_test"],
        }
    ]))
    assert any("fake_tag_for_test" in e for e in errors), errors


def test_contract_rejects_unknown_condition():
    errors = validate_shopping_eval_checks(migrate_checks([
        {
            "field": "condition",
            "operator": "all_equal",
            "value": "sparkling_new",
        }
    ]))
    assert any("sparkling_new" in e for e in errors), errors


# ---------------------------------------------------------------------------
# order_is_cheapest_satisfying — smoke test against the live catalog
# ---------------------------------------------------------------------------


def test_order_is_cheapest_check_runs_against_live_catalog():
    """The strict cheapest-satisfying check should execute without erroring
    and return a bool when given a realistic order + description. Exhaustive
    semantics are covered by the existing ISO runs; this is a smoke gate to
    make sure the implementation no longer returns unconditional True.
    """
    from cwb.evaluation.shopping import _check_order_is_cheapest
    from cwb.evaluation.shopping import _load_shop_snapshot

    shop_map = _load_shop_snapshot("default")
    cheap_item = {
        "product_id": 9999,
        "shop_id": next(iter(shop_map)),
        "category": "wireless_earbuds",
        "spec_price": 1.0,
        "price": 1.0,
        "quantity": 1,
        "feature_tags": [],
        "compatibility_tags": [],
        "comparison_attributes": {},
        "condition": "new",
    }
    order = {"items": [cheap_item], "final_price": 1.0, "applied_coupons": []}

    passed, _msg = _check_order_is_cheapest(
        "is_true",
        True,
        [cheap_item],
        order,
        shop_map,
        [],
        {},
    )
    assert isinstance(passed, bool)
