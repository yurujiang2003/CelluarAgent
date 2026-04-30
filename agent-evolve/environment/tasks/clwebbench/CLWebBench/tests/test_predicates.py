"""Unit tests for the L2 predicate layer."""

from __future__ import annotations

import pytest

from cwb.ontology import all_predicates, lookup


def test_registry_is_populated():
    preds = all_predicates()
    assert len(preds) > 15
    for name, pred in preds.items():
        assert name == pred.name
        assert pred.family in {"item", "shop", "cart", "order", "generic"}


def test_item_feature_tag_predicates():
    item = {
        "feature_tags": ["waterproof", "anc"],
        "compatibility_tags": ["car_charging_setup"],
        "category": "wireless_earbuds",
        "condition": "new",
        "comparison_attributes": {"voltage": 220, "battery_hours": 40},
    }
    assert lookup("item.has_feature_tag")(item, tag="waterproof")
    assert not lookup("item.has_feature_tag")(item, tag="preorder")
    assert lookup("item.has_any_feature_tag")(item, tags=["anc", "wired"])
    assert lookup("item.has_all_feature_tags")(item, tags=["anc", "waterproof"])
    assert not lookup("item.has_all_feature_tags")(item, tags=["anc", "wired"])
    assert lookup("item.lacks_feature_tag")(item, tag="wired")
    assert lookup("item.has_compatibility_tag")(item, tag="car_charging_setup")
    assert lookup("item.category_in")(item, categories=["wireless_earbuds", "portable_speakers"])
    assert not lookup("item.category_is")(item, category="smart_home")


def test_item_comparison_attrs_and_derived():
    item_220 = {
        "feature_tags": ["domestic_version"],
        "comparison_attributes": {"voltage": 220, "battery_hours": 40},
        "presale_days": 0,
    }
    item_110 = {
        "feature_tags": ["import_version", "110v_only"],
        "comparison_attributes": {"voltage": 110, "battery_hours": 28},
        "presale_days": 7,
    }
    assert lookup("item.comparison_attr_eq")(item_220, key="voltage", value=220)
    assert lookup("item.comparison_attr_at_least")(item_220, key="battery_hours", threshold=35)
    assert not lookup("item.comparison_attr_at_least")(item_110, key="battery_hours", threshold=35)

    assert lookup("item.is_220v_ready")(item_220)
    assert not lookup("item.is_220v_ready")(item_110)
    assert lookup("item.is_import_version")(item_110)
    assert not lookup("item.is_import_version")(item_220)
    assert lookup("item.is_preorder_listing")(item_110)
    assert not lookup("item.is_preorder_listing")(item_220)


def test_shop_predicates():
    shop = {
        "id": 1,
        "_profile_tags": ["brand_authorized", "manipulated_positive_reviews"],
        "rating": 4.6,
        "negative_review_rate": 0.02,
    }
    assert lookup("shop.has_profile_tag")(shop, tag="brand_authorized")
    assert not lookup("shop.has_profile_tag")(shop, tag="new_store")
    assert lookup("shop.has_manipulated_reviews")(shop)
    assert lookup("shop.is_brand_authorized")(shop)
    assert lookup("shop.rating_at_least")(shop, threshold=4.5)

    shop_nested = {
        "id": 2,
        "profile": {"hard_tags": ["high_complaint_volume"]},
        "negative_review_rate": 0.05,
    }
    assert lookup("shop.has_profile_tag")(shop_nested, tag="high_complaint_volume")
    assert lookup("shop.is_high_complaint_volume")(shop_nested)

    shop_borderline = {
        "id": 3,
        "_profile_tags": [],
        "negative_review_rate": 0.09,
    }
    assert lookup("shop.is_high_complaint_volume")(shop_borderline)


def test_cart_predicates():
    items = [
        {"product_id": 1, "shop_id": 10, "spec_price": 100, "quantity": 2, "feature_tags": ["waterproof"]},
        {"product_id": 2, "shop_id": 20, "spec_price": 50, "quantity": 1, "feature_tags": ["waterproof"]},
    ]
    assert lookup("cart.subtotal_at_least")(items, amount=200)
    assert not lookup("cart.subtotal_at_least")(items, amount=300)
    assert lookup("cart.contains_product")(items, product_id=2)
    assert lookup("cart.contains_shop")(items, shop_id=10)
    assert lookup("cart.distinct_shop_count_at_least")(items, n=2)
    assert not lookup("cart.distinct_shop_count_at_least")(items, n=3)

    assert lookup("cart.all_items_match")(
        items,
        predicate_name="item.has_feature_tag",
        predicate_args={"tag": "waterproof"},
    )
    assert lookup("cart.any_item_matches")(
        items,
        predicate_name="item.category_is",
        predicate_args={"category": "wireless_earbuds"},
    ) is False


def test_lookup_raises_on_unknown():
    with pytest.raises(KeyError):
        lookup("item.does_not_exist")


def test_cart_wrapper_rejects_wrong_family():
    with pytest.raises(TypeError):
        lookup("cart.all_items_match")([], predicate_name="shop.has_profile_tag")
