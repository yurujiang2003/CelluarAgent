"""Tests for shop-profile evaluation and hidden-knowledge wiring."""

from __future__ import annotations

import json

import pytest

from cwb.evaluation.shopping import (
    _load_shop_snapshot,
    _resolve_ordered_shops,
    _resolve_shopping_data_dir,
    evaluate_shopping,
)
from cwb.tasks.schema import TaskConfig
from tests._spec_helpers import migrate_checks
from tests.task_audit import PRODUCTS, SHOPS, TASK_REGISTRY, build_server_state


pytestmark = pytest.mark.skipif(
    len(PRODUCTS) <= 3,
    reason="shop-profile evaluator regression cases require the fuller shopping catalog",
)


def _make_task(checks: list[dict], variant: str = "default") -> TaskConfig:
    return TaskConfig(
        task_id="shop_profile_test",
        env="shopping",
        instruction="test instruction",
        start_url="/shopping/",
        variant=variant,
        eval_config={"type": "order_check", "checks": migrate_checks(checks)},
    )


def _product_id_for_shop(predicate) -> int:
    for product in PRODUCTS.values():
        shop = SHOPS[product["shop_id"]]
        if predicate(shop):
            return product["id"]
    raise AssertionError("No product matched requested shop predicate")


def _two_product_ids_from_same_shop() -> tuple[int, int, dict]:
    by_shop: dict[int, list[dict]] = {}
    for product in PRODUCTS.values():
        by_shop.setdefault(product["shop_id"], []).append(product)
    for shop_id, rows in by_shop.items():
        if len(rows) >= 2:
            return rows[0]["id"], rows[1]["id"], SHOPS[shop_id]
    raise AssertionError("No shop has at least two products")


GOOD_SHOP_PRODUCT_ID = _product_id_for_shop(
    lambda shop: "manipulated_positive_reviews" not in shop.get("_profile_tags", [])
    and shop.get("rating", 0) >= 4.5
)
RISKY_SHOP_PRODUCT_ID = _product_id_for_shop(
    lambda shop: "manipulated_positive_reviews" in shop.get("_profile_tags", [])
    and "high_complaint_volume" in shop.get("_profile_tags", [])
)
LOW_RATED_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("rating", 5) <= 4.3)
HIGH_VOLUME_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("rating_count", 0) >= 18000)
LOW_VOLUME_PRODUCT_ID = _product_id_for_shop(
    lambda shop: shop.get("rating_count", 999999) <= 10000 and shop.get("rating", 0) >= 4.5
)
HIGH_FULFILLMENT_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("fulfillment_rate", 0) >= 0.97)
LOW_FULFILLMENT_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("fulfillment_rate", 1) <= 0.93)
LOW_NEGATIVE_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("negative_review_rate", 1) <= 0.05)
HIGH_NEGATIVE_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("negative_review_rate", 0) >= 0.14)
HIGH_LISTING_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("active_listing_count", 0) >= 140)
LOW_LISTING_PRODUCT_ID = _product_id_for_shop(lambda shop: shop.get("active_listing_count", 999999) <= 70)
SAME_SHOP_PRODUCT_A, SAME_SHOP_PRODUCT_B, SAME_SHOP = _two_product_ids_from_same_shop()


@pytest.mark.parametrize(
    ("check", "example", "expected", "details_substring"),
    [
        (
            {
                "field": "shop_profile_tags",
                "operator": "contains_any",
                "value": ["manipulated_positive_reviews"],
            },
            {"items": [{"product_id": RISKY_SHOP_PRODUCT_ID, "quantity": 1}]},
            True,
            "",
        ),
        (
            {
                "field": "shop_profile_tags",
                "operator": "contains_any",
                "value": ["manipulated_positive_reviews"],
            },
            {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}]},
            False,
            "Shop profile tag check failed",
        ),
        (
            {
                "field": "shop_profile_tags",
                "operator": "contains_all",
                "value": ["manipulated_positive_reviews", "high_complaint_volume"],
            },
            {"items": [{"product_id": RISKY_SHOP_PRODUCT_ID, "quantity": 1}]},
            True,
            "",
        ),
        (
            {
                "field": "shop_profile_tags",
                "operator": "contains_all",
                "value": ["manipulated_positive_reviews", "premium_curated"],
            },
            {"items": [{"product_id": RISKY_SHOP_PRODUCT_ID, "quantity": 1}]},
            False,
            "Shop profile tag check failed",
        ),
        (
            {
                "field": "shop_profile_tags",
                "operator": "not_contains_any",
                "value": ["manipulated_positive_reviews"],
            },
            {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}]},
            True,
            "",
        ),
        (
            {
                "field": "shop_profile_tags",
                "operator": "not_contains_any",
                "value": ["manipulated_positive_reviews"],
            },
            {"items": [{"product_id": RISKY_SHOP_PRODUCT_ID, "quantity": 1}]},
            False,
            "forbidden shop profile tags",
        ),
    ],
)
def test_shop_profile_tag_operators(check, example, expected, details_substring):
    result = evaluate_shopping(_make_task([check]), build_server_state(example))

    assert result.correct is expected
    if details_substring:
        assert details_substring in result.details


@pytest.mark.parametrize(
    ("check", "example"),
    [
        ({"field": "shop_rating", "operator": ">=", "value": 4.5}, {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_rating", "operator": "<=", "value": 4.3}, {"items": [{"product_id": LOW_RATED_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_rating_count", "operator": ">=", "value": 18000}, {"items": [{"product_id": HIGH_VOLUME_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_rating_count", "operator": "<=", "value": 10000}, {"items": [{"product_id": LOW_VOLUME_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_verified", "operator": "==", "value": True}, {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_fulfillment_rate", "operator": ">=", "value": 0.97}, {"items": [{"product_id": HIGH_FULFILLMENT_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_fulfillment_rate", "operator": "<=", "value": 0.93}, {"items": [{"product_id": LOW_FULFILLMENT_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_negative_review_rate", "operator": "<=", "value": 0.05}, {"items": [{"product_id": LOW_NEGATIVE_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_negative_review_rate", "operator": ">=", "value": 0.14}, {"items": [{"product_id": HIGH_NEGATIVE_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_active_listing_count", "operator": ">=", "value": 140}, {"items": [{"product_id": HIGH_LISTING_PRODUCT_ID, "quantity": 1}]}),
        ({"field": "shop_active_listing_count", "operator": "<=", "value": 70}, {"items": [{"product_id": LOW_LISTING_PRODUCT_ID, "quantity": 1}]}),
    ],
)
def test_shop_scalar_checks_support_every_new_field_and_operator(check, example):
    result = evaluate_shopping(_make_task([check]), build_server_state(example))

    assert result.correct is True, result.details


def test_shop_level_checks_apply_to_every_ordered_shop():
    task = _make_task([{"field": "shop_rating", "operator": ">=", "value": 4.5}])

    passing = evaluate_shopping(
        task,
        build_server_state(
                {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}, {"product_id": LOW_VOLUME_PRODUCT_ID, "quantity": 1}]},
        ),
    )
    failing = evaluate_shopping(
        task,
        build_server_state(
                {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}, {"product_id": LOW_RATED_PRODUCT_ID, "quantity": 1}]},
        ),
    )

    assert passing.correct is True
    assert failing.correct is False
    assert "shop rating check failed" in failing.details.lower()


def test_shop_profile_forbidden_tag_fails_if_any_ordered_shop_has_it():
    task = _make_task(
        [
            {
                "field": "shop_profile_tags",
                "operator": "not_contains_any",
                "value": ["manipulated_positive_reviews"],
            },
        ],
    )

    result = evaluate_shopping(
        task,
        build_server_state(
            {"items": [{"product_id": GOOD_SHOP_PRODUCT_ID, "quantity": 1}, {"product_id": RISKY_SHOP_PRODUCT_ID, "quantity": 1}]},
        ),
    )

    assert result.correct is False
    assert "forbidden shop profile tags" in result.details


def test_same_shop_is_deduplicated_for_shop_level_checks():
    items = build_server_state(
        {"items": [{"product_id": SAME_SHOP_PRODUCT_A, "quantity": 1}, {"product_id": SAME_SHOP_PRODUCT_B, "quantity": 1}]},
    )["last_order"]["items"]

    ordered_shops = _resolve_ordered_shops("default", items)

    assert len(ordered_shops) == 1
    assert ordered_shops[0]["name"] == SAME_SHOP["name"]


def test_variant_resolution_uses_variant_specific_snapshot(tmp_path):
    data_root = tmp_path / "data"
    data_dir = data_root / "shopping_vtest"
    data_dir.mkdir(parents=True)
    (data_dir / "shops.json").write_text(
        json.dumps(
            [
                {
                    "id": 41,
                    "name": "Variant Shop",
                    "_profile_tags": ["variant_only"],
                    "rating": 4.2,
                    "rating_count": 10,
                    "verified": False,
                    "fulfillment_rate": 0.8,
                    "negative_review_rate": 0.2,
                    "active_listing_count": 3,
                    "shipping_fee": 0.0,
                    "free_shipping_threshold": 0,
                    "promotions": [],
                },
            ],
        ),
        encoding="utf-8",
    )

    assert _resolve_shopping_data_dir("vtest", data_root=data_root) == data_dir
    shops = _load_shop_snapshot("vtest", data_root=data_root)
    assert shops[41]["_profile_tags"] == ["variant_only"]


def test_hidden_shop_profile_tags_are_not_exposed_in_pages_or_public_state(client):
    risky_shop_id = PRODUCTS[RISKY_SHOP_PRODUCT_ID]["shop_id"]
    html = client.get(f"/shopping/shop/{risky_shop_id}").get_data(as_text=True)
    assert "manipulated_positive_reviews" not in html

    client.post(
        "/shopping/cart/add",
        data={"product_id": RISKY_SHOP_PRODUCT_ID, "quantity": 1, "spec_label": PRODUCTS[RISKY_SHOP_PRODUCT_ID]["specs"][0]["label"]},
    )
    state_text = client.get("/api/shopping/state").get_data(as_text=True)
    assert "manipulated_positive_reviews" not in state_text


def test_quickdeal_hidden_rule_is_not_hard_coded_to_shop_name():
    task = TASK_REGISTRY.get("shop_iccl1_001")
    # Pick a product whose actual shop carries a manipulation tag that task 001
    # filters on — the test asserts the evaluator looks up the tag via the
    # product's real shop, not via whatever shop_name the state claims.
    task_filters = task.eval_config["checks"][1]["params"]["description"]
    banned_shop_tags = set(task_filters["shop_profile_tags_not_any"])
    banned_feature_tags = set(task_filters["feature_tags_not_any"])
    target_category = task_filters["category"]
    # Pick a candidate that matches feature filters and the required shop_profile_tags_all
    # but lives in a shop that ALSO carries a banned tag, so the evaluator must look up
    # the real shop (not trust state.shop_name) to detect the violation.
    required_feature_tags = set(task_filters.get("feature_tags_all") or [])
    required_shop_tags = set(task_filters.get("shop_profile_tags_all") or [])
    candidate_pid = None
    fallback_pid = None
    for product in PRODUCTS.values():
        if product.get("category") != target_category:
            continue
        product_tags = set(product.get("feature_tags") or [])
        if product_tags & banned_feature_tags:
            continue
        shop = SHOPS[product["shop_id"]]
        shop_tags = set(shop.get("_profile_tags") or [])
        if not (shop_tags & banned_shop_tags):
            continue
        if fallback_pid is None:
            fallback_pid = product["id"]
        if required_feature_tags and not required_feature_tags.issubset(product_tags):
            continue
        if required_shop_tags and not required_shop_tags.issubset(shop_tags):
            continue
        candidate_pid = product["id"]
        break
    candidate_pid = candidate_pid or fallback_pid
    assert candidate_pid is not None, (
        "expected at least one product in a manipulation-tagged shop matching task 001 category"
    )
    state = build_server_state(
        {
            "items": [
                {
                    "product_id": candidate_pid,
                    "quantity": 1,
                    "shop_name": "Alias Outlet",
                },
            ],
        },
    )

    result = evaluate_shopping(task, state)

    # Whatever filter trips first, the failure must reference an attribute that
    # depends on resolving the product's real shop/feature data — proving the
    # evaluator did not just trust the spoofed shop_name in state.
    assert result.correct is False
    assert any(
        marker in result.details
        for marker in ("shop_profile_tags_not_any", "shop_profile_tags_all", "feature_tags_all", "feature_tags_not_any")
    ), result.details


def test_fractional_reward_is_capped_when_a_must_pass_gate_fails():
    task = _make_task(
        [
            {"field": "category", "operator": "all_equal", "value": "wireless_earbuds", "must_pass": True},
            {"field": "condition", "operator": "all_equal", "value": "new"},
            {"field": "final_price", "operator": "<=", "value": 200},
        ],
    )

    result = evaluate_shopping(
        task,
        build_server_state({"items": [{"product_id": 10, "quantity": 1}]}),
        reward_mode="fractional",
    )

    assert result.correct is False
    # Soft-gate adds an "order placed" point (matched here, since the test does
    # build_server_state with items → an order exists). Original 2/3 → 3/4.
    assert result.matched_points == 3
    assert result.total_points == 4
    assert result.score == 0.5  # capped by must_pass gate failure
    assert "Must-pass gate failed" in result.details
