"""Tests for the open-set effect plugin registry.

Covers:
  * registry: register / lookup / duplicate guard / unknown name
  * each built-in plugin (percent_off, tiered_subtract,
    buy_m_get_n_cheapest_free, free_shipping_in_scope)
  * framework invariants enforced by :func:`apply_effect`:
        - item_discount is clamped to ``[0, target_subtotal]``
        - waive_shop_shipping is coerced to a frozenset[int]
        - negative / NaN-like raw outputs are squashed
  * end-to-end: a plugin-based ``RuleEffect`` plugs into
    :meth:`RuleBundle.compute_breakdown` and produces the expected
    ``final_price``, while legacy ``SUBTRACT_FIXED`` coupons built from
    the same bundle remain unaffected.
"""

from __future__ import annotations

import pytest

from cwb.ontology.effect_plugins import (
    EffectContext,
    EffectResult,
    apply_effect,
    lookup_effect,
    register_effect,
    registered_effect_names,
)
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


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _mk_ctx(
    *,
    target_items=(),
    target_subtotal: float | None = None,
    all_items=None,
    shop_subtotals=None,
    shipping_subtotal: float = 0.0,
    shop_ids=(),
) -> EffectContext:
    items = tuple(target_items)
    subtotal = target_subtotal
    if subtotal is None:
        subtotal = sum(
            float(i.get("spec_price", i.get("price", 0.0)))
            * int(i.get("quantity", 1) or 1)
            for i in items
        )
    return EffectContext(
        target_items=items,
        target_subtotal=float(subtotal),
        all_items=tuple(all_items if all_items is not None else items),
        shop_subtotals=dict(shop_subtotals or {}),
        shipping_subtotal=float(shipping_subtotal),
        shop_ids_in_scope=frozenset(int(s) for s in shop_ids),
    )


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def test_builtin_plugins_are_registered():
    names = set(registered_effect_names())
    # The four shipped-with-the-framework plugins must always be available.
    assert {
        "percent_off",
        "tiered_subtract",
        "buy_m_get_n_cheapest_free",
        "free_shipping_in_scope",
    }.issubset(names)


def test_register_effect_refuses_duplicate_names():
    @register_effect("pluginregtest_unique_once")
    def _once(ctx, params):
        return EffectResult()

    with pytest.raises(ValueError, match="already registered"):
        @register_effect("pluginregtest_unique_once")
        def _twice(ctx, params):
            return EffectResult()


def test_lookup_unknown_name_is_keyerror():
    with pytest.raises(KeyError, match="unknown effect plugin"):
        lookup_effect("definitely_not_a_real_plugin_xyz")


# ---------------------------------------------------------------------------
# built-in plugin behaviour
# ---------------------------------------------------------------------------


def test_percent_off_computes_fraction_of_target_subtotal():
    ctx = _mk_ctx(target_subtotal=200.0)
    res = apply_effect("percent_off", ctx, {"percent": 15})
    assert res.item_discount == 30.0


def test_percent_off_respects_max_discount_cap():
    ctx = _mk_ctx(target_subtotal=500.0)
    res = apply_effect("percent_off", ctx, {"percent": 20, "max_discount": 25})
    # 20% of 500 = 100, but cap is 25.
    assert res.item_discount == 25.0


def test_percent_off_zero_percent_is_no_op():
    ctx = _mk_ctx(target_subtotal=100.0)
    res = apply_effect("percent_off", ctx, {"percent": 0})
    assert res.item_discount == 0.0


def test_tiered_subtract_picks_highest_matching_tier():
    ctx = _mk_ctx(target_subtotal=150.0)
    params = {
        "tiers": [
            {"threshold": 50, "discount": 5},
            {"threshold": 100, "discount": 15},
            {"threshold": 200, "discount": 40},  # not reached
        ]
    }
    res = apply_effect("tiered_subtract", ctx, params)
    assert res.item_discount == 15.0


def test_tiered_subtract_below_all_thresholds_is_zero():
    ctx = _mk_ctx(target_subtotal=10.0)
    params = {"tiers": [{"threshold": 50, "discount": 5}]}
    res = apply_effect("tiered_subtract", ctx, params)
    assert res.item_discount == 0.0


def test_buy_m_get_n_cheapest_free_flattens_quantities():
    items = [
        {"product_id": 1, "price": 30, "quantity": 2},
        {"product_id": 2, "price": 50, "quantity": 1},
    ]
    ctx = _mk_ctx(target_items=items)
    res = apply_effect("buy_m_get_n_cheapest_free", ctx, {"m": 2, "n": 1})
    # Flattened unit prices: [30, 30, 50]. One group of size 3 → cheapest 1 free = 30.
    assert res.item_discount == 30.0


def test_buy_m_get_n_multiple_groups():
    items = [
        {"product_id": 1, "price": 10, "quantity": 3},
        {"product_id": 2, "price": 20, "quantity": 3},
    ]
    ctx = _mk_ctx(target_items=items)
    res = apply_effect("buy_m_get_n_cheapest_free", ctx, {"m": 2, "n": 1})
    # Units: [10,10,10,20,20,20]. Groups of size 3 → 2 groups; cheapest 2 free = 10+10.
    assert res.item_discount == 20.0


def test_buy_m_get_n_insufficient_units_is_no_op():
    items = [{"product_id": 1, "price": 10, "quantity": 1}]
    ctx = _mk_ctx(target_items=items)
    res = apply_effect("buy_m_get_n_cheapest_free", ctx, {"m": 2, "n": 1})
    assert res.item_discount == 0.0


def test_buy_m_get_n_invalid_params_is_no_op():
    items = [{"product_id": 1, "price": 10, "quantity": 10}]
    ctx = _mk_ctx(target_items=items)
    assert apply_effect("buy_m_get_n_cheapest_free", ctx, {"m": 0, "n": 1}).item_discount == 0.0
    assert apply_effect("buy_m_get_n_cheapest_free", ctx, {"m": 1, "n": 0}).item_discount == 0.0


def test_free_shipping_in_scope_waives_only_scoped_shops():
    ctx = _mk_ctx(
        target_subtotal=50.0,
        shipping_subtotal=12.0,
        shop_ids=(3, 7),
    )
    res = apply_effect("free_shipping_in_scope", ctx, {})
    assert res.waive_shop_shipping == frozenset({3, 7})
    assert res.item_discount == 0.0


def test_free_shipping_in_scope_gated_by_min_spend():
    ctx = _mk_ctx(
        target_subtotal=30.0,
        shipping_subtotal=12.0,
        shop_ids=(3,),
    )
    res = apply_effect("free_shipping_in_scope", ctx, {"min_spend": 50})
    assert res.waive_shop_shipping == frozenset()


# ---------------------------------------------------------------------------
# framework invariants
# ---------------------------------------------------------------------------


def test_apply_effect_clamps_item_discount_to_target_subtotal():
    # A buggy plugin that returns a discount larger than the target
    # subtotal must not cause a negative line item or negative final
    # price. apply_effect clamps the value regardless of what the plugin
    # returns.
    @register_effect("pluginregtest_overshoot")
    def _overshoot(ctx, params):
        return EffectResult(item_discount=9999.0)

    ctx = _mk_ctx(target_subtotal=100.0)
    res = apply_effect("pluginregtest_overshoot", ctx, {})
    assert res.item_discount == 100.0


def test_apply_effect_clamps_negative_item_discount_to_zero():
    @register_effect("pluginregtest_negative")
    def _neg(ctx, params):
        return EffectResult(item_discount=-42.0)

    ctx = _mk_ctx(target_subtotal=100.0)
    res = apply_effect("pluginregtest_negative", ctx, {})
    assert res.item_discount == 0.0


def test_apply_effect_coerces_waive_shop_shipping_to_int_frozenset():
    @register_effect("pluginregtest_ship_ids")
    def _ship(ctx, params):
        return EffectResult(waive_shop_shipping=frozenset({"5", 7}))

    ctx = _mk_ctx(shop_ids=(5, 7))
    res = apply_effect("pluginregtest_ship_ids", ctx, {})
    assert res.waive_shop_shipping == frozenset({5, 7})


# ---------------------------------------------------------------------------
# end-to-end: plugin-backed RuleEffect inside RuleBundle.compute_breakdown
# ---------------------------------------------------------------------------


def _two_shop_world():
    shop_map = {
        1: {"id": 1, "name": "Shop A"},
        2: {"id": 2, "name": "Shop B"},
    }
    items = [
        {"product_id": 100, "shop_id": 1, "price": 100.0, "spec_price": 100.0, "quantity": 1},
        {"product_id": 101, "shop_id": 1, "price": 80.0, "spec_price": 80.0, "quantity": 1},
        {"product_id": 200, "shop_id": 2, "price": 60.0, "spec_price": 60.0, "quantity": 2},
    ]
    return shop_map, items


def test_plugin_effect_drives_coupon_discount_end_to_end():
    shop_map, items = _two_shop_world()

    bundle = RuleBundle()
    bundle.add(
        Rule(
            id="e2e_percent",
            kind=RuleKind.COUPON,
            scope=RuleScope.CART,
            trigger=RuleTrigger(shop_ids=(1,)),
            effect=RuleEffect(
                kind=EffectKind.PLUGIN,
                plugin_name="percent_off",
                plugin_params={"percent": 10},
            ),
        )
    )

    breakdown = bundle.compute_breakdown(items, shop_map, ["e2e_percent"])
    # Shop 1 subtotal = 180 → 10% off = 18.00
    assert breakdown["coupon_discount"] == 18.0
    # Shop 2 items untouched.
    assert breakdown["subtotal"] == 180.0 + 120.0
    assert breakdown["final_price"] == pytest.approx(180.0 + 120.0 - 18.0, abs=1e-6)


def test_plugin_effect_never_drives_final_price_negative():
    # A bogus plugin that demands $9999 off must still produce a
    # non-negative final price thanks to the apply_effect clamp.
    @register_effect("pluginregtest_e2e_overshoot")
    def _overshoot(ctx, params):
        return EffectResult(item_discount=9999.0)

    shop_map, items = _two_shop_world()

    bundle = RuleBundle()
    bundle.add(
        Rule(
            id="e2e_overshoot",
            kind=RuleKind.COUPON,
            scope=RuleScope.CART,
            trigger=RuleTrigger(shop_ids=(1,)),
            effect=RuleEffect(
                kind=EffectKind.PLUGIN,
                plugin_name="pluginregtest_e2e_overshoot",
                plugin_params={},
            ),
        )
    )

    breakdown = bundle.compute_breakdown(items, shop_map, ["e2e_overshoot"])
    # Discount clamped to target subtotal (shop 1 = 180.0); final price
    # equals remaining shop-2 subtotal (no shipping in this world).
    assert breakdown["coupon_discount"] == 180.0
    assert breakdown["final_price"] == 120.0


def test_plugin_free_shipping_integrates_with_waiver_pipeline():
    shop_map = {
        1: {"id": 1, "name": "Shop A"},
    }
    # Shop has a shipping rule that charges $10 unless free_shipping_threshold is met.
    items = [
        {"product_id": 1, "shop_id": 1, "price": 30.0, "spec_price": 30.0, "quantity": 1},
    ]
    bundle = build_rulebundle(
        shops=[
            {
                "id": 1,
                "name": "Shop A",
                "shipping_fee": 10.0,
                "free_shipping_threshold": 999999.0,  # effectively never free
            }
        ],
        coupons=[
            {
                "id": "ship_coupon",
                "effect_plugin": "free_shipping_in_scope",
                "effect_params": {},
                "applicable_shop_ids": [1],
            }
        ],
    )

    # Without coupon: subtotal 30 + shipping 10 = 40
    no_coupon = bundle.compute_breakdown(items, shop_map, [])
    assert no_coupon["final_price"] == 40.0
    assert no_coupon["shipping"] == 10.0

    # With coupon: shipping waived via plugin path
    with_coupon = bundle.compute_breakdown(items, shop_map, ["ship_coupon"])
    assert with_coupon["shipping"] == 0.0
    assert with_coupon["final_price"] == 30.0


# ---------------------------------------------------------------------------
# build_rulebundle wiring
# ---------------------------------------------------------------------------


def test_build_rulebundle_accepts_effect_plugin_on_coupon():
    bundle = build_rulebundle(
        shops=[],
        coupons=[
            {
                "id": "p1",
                "effect_plugin": "percent_off",
                "effect_params": {"percent": 20},
                "applicable_shop_ids": [5],
            }
        ],
    )
    rule = bundle.rules["p1"]
    assert rule.effect.kind is EffectKind.PLUGIN
    assert rule.effect.plugin_name == "percent_off"
    assert rule.effect.plugin_params == {"percent": 20}


def test_build_rulebundle_rejects_unknown_plugin_name():
    with pytest.raises(KeyError, match="unknown effect plugin"):
        build_rulebundle(
            shops=[],
            coupons=[
                {
                    "id": "bogus",
                    "effect_plugin": "not_a_plugin",
                    "effect_params": {},
                }
            ],
        )


def test_build_rulebundle_rejects_non_mapping_effect_params():
    with pytest.raises(ValueError, match="effect_params must be a mapping"):
        build_rulebundle(
            shops=[],
            coupons=[
                {
                    "id": "badparams",
                    "effect_plugin": "percent_off",
                    "effect_params": [("percent", 10)],
                }
            ],
        )


def test_legacy_coupons_untouched_by_plugin_path():
    # A coupon with discount_type=fixed and no effect_plugin must still
    # produce the legacy SUBTRACT_FIXED effect (this is the backwards-
    # compat contract that keeps the existing 42 coupons intact).
    bundle = build_rulebundle(
        shops=[],
        coupons=[
            {
                "id": "legacy",
                "discount_type": "fixed",
                "discount_value": 5,
            }
        ],
    )
    rule = bundle.rules["legacy"]
    assert rule.effect.kind is EffectKind.SUBTRACT_FIXED
    assert rule.effect.amount == 5.0
    assert rule.effect.plugin_name is None
