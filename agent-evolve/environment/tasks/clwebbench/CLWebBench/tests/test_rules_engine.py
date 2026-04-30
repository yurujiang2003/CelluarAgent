"""Behavioural tests for :mod:`cwb.ontology.rules`.

Covers the pieces Phase 4 depends on:
  * RuleTrigger.matches (filtering + min_spend)
  * RuleBundle.evaluate_coupon_eligibility
  * RuleBundle.maximal_eligible_discount (stackable vs non-stackable)
"""

from __future__ import annotations

from cwb.ontology.rules import (
    EffectKind,
    Rule,
    RuleBundle,
    RuleEffect,
    RuleKind,
    RuleScope,
    RuleTrigger,
    build_rulebundle,
)


def _coupon_rule(
    cid: str,
    *,
    amount: float = 0.0,
    shop_ids: tuple[int, ...] | None = None,
    product_ids: tuple[int, ...] | None = None,
    min_spend: float = 0.0,
    stackable: bool = True,
    kind: EffectKind = EffectKind.SUBTRACT_FIXED,
) -> Rule:
    return Rule(
        id=cid,
        kind=RuleKind.COUPON,
        scope=RuleScope.CART,
        trigger=RuleTrigger(min_spend=min_spend, shop_ids=shop_ids, product_ids=product_ids),
        effect=RuleEffect(kind=kind, amount=amount),
        stackable=stackable,
    )


def test_trigger_respects_shop_filter_and_min_spend():
    trigger = RuleTrigger(shop_ids=(1,), min_spend=150)
    items = [
        {"product_id": 1, "shop_id": 1, "spec_price": 80, "quantity": 2},
        {"product_id": 2, "shop_id": 2, "spec_price": 500, "quantity": 1},
    ]
    ok, relevant = trigger.matches(candidate_items=items, shop=None)
    assert ok
    assert [i["product_id"] for i in relevant] == [1]

    trigger_unmet = RuleTrigger(shop_ids=(1,), min_spend=200)
    ok, _ = trigger_unmet.matches(candidate_items=items, shop=None)
    assert not ok


def test_maximal_discount_prefers_stackable_sum_over_exclusive_single():
    bundle = RuleBundle()
    bundle.add(_coupon_rule("c1", amount=20, stackable=True))
    bundle.add(_coupon_rule("c2", amount=15, stackable=True))
    bundle.add(_coupon_rule("x1", amount=40, stackable=False))

    items = [{"product_id": 1, "shop_id": 1, "spec_price": 100, "quantity": 1}]

    total, chosen = bundle.maximal_eligible_discount(items)
    assert total == 40.0
    assert chosen == ["x1"]


def test_maximal_discount_picks_stackable_when_larger():
    bundle = RuleBundle()
    bundle.add(_coupon_rule("c1", amount=20, stackable=True))
    bundle.add(_coupon_rule("c2", amount=30, stackable=True))
    bundle.add(_coupon_rule("x1", amount=40, stackable=False))

    items = [{"product_id": 1, "shop_id": 1, "spec_price": 1000, "quantity": 1}]

    total, chosen = bundle.maximal_eligible_discount(items)
    assert total == 50.0
    assert sorted(chosen) == ["c1", "c2"]


def test_maximal_discount_filters_by_eligibility():
    bundle = RuleBundle()
    bundle.add(_coupon_rule("c_shop1", amount=25, shop_ids=(1,), stackable=True))
    bundle.add(_coupon_rule("c_shop2", amount=40, shop_ids=(2,), stackable=True))

    items = [{"product_id": 1, "shop_id": 1, "spec_price": 500, "quantity": 1}]
    total, chosen = bundle.maximal_eligible_discount(items)
    assert total == 25.0
    assert chosen == ["c_shop1"]


def test_evaluate_coupon_eligibility():
    bundle = RuleBundle()
    bundle.add(_coupon_rule("c1", amount=10, min_spend=200))

    cheap = [{"product_id": 1, "shop_id": 1, "spec_price": 50, "quantity": 1}]
    rich = [{"product_id": 2, "shop_id": 1, "spec_price": 250, "quantity": 1}]

    ok_cheap, _ = bundle.evaluate_coupon_eligibility("c1", cheap)
    ok_rich, _ = bundle.evaluate_coupon_eligibility("c1", rich)
    assert not ok_cheap
    assert ok_rich


def test_trigger_supports_property_based_item_scope():
    """``item_scope`` lets a coupon declare "any item matching this description"
    so adding a new SKU that fits the description picks up the coupon with no
    edits to the coupon's ID lists.
    """
    trigger = RuleTrigger(
        shop_ids=(5,),
        item_scope={"category_any": ["wireless_earbuds", "sport_earbuds"]},
    )
    items = [
        {
            "product_id": 99,
            "shop_id": 5,
            "category": "wireless_earbuds",
            "feature_tags": ["anc"],
            "spec_price": 120,
            "quantity": 1,
        },
        {
            "product_id": 100,
            "shop_id": 5,
            "category": "smart_home",
            "feature_tags": ["hub"],
            "spec_price": 80,
            "quantity": 1,
        },
    ]
    ok, relevant = trigger.matches(candidate_items=items, shop=None)
    assert ok
    assert [i["product_id"] for i in relevant] == [99]


def test_build_rulebundle_wires_item_scope_into_trigger():
    coupons = [
        {
            "id": "earbuds_coupon",
            "source": "shop",
            "shop_id": 5,
            "discount_type": "fixed",
            "discount_value": 20,
            "min_spend": 0,
            "applicable_shop_ids": [5],
            "applicable_product_ids": None,
            "item_scope": {"category_any": ["wireless_earbuds"]},
            "stackable": True,
        }
    ]
    bundle = build_rulebundle([], coupons)
    rule = bundle.rules["earbuds_coupon"]
    assert rule.trigger.item_scope == {"category_any": ["wireless_earbuds"]}


def test_build_rulebundle_from_legacy_catalog_covers_all():
    shops = [
        {
            "id": 1,
            "name": "ShopOne",
            "shipping_fee": 10,
            "free_shipping_threshold": 100,
            "promotions": [{"type": "full_reduction", "threshold": 300, "discount": 30}],
        }
    ]
    coupons = [
        {
            "id": "C1",
            "source": "shop",
            "shop_id": 1,
            "discount_type": "fixed",
            "discount_value": 20,
            "min_spend": 100,
            "applicable_shop_ids": [1],
            "stackable": True,
        }
    ]
    bundle = build_rulebundle(shops, coupons)
    assert "C1" in bundle.rules
    assert any(r.kind is RuleKind.SHOP_PROMOTION for r in bundle.rules.values())
    assert any(r.kind is RuleKind.SHIPPING for r in bundle.rules.values())
