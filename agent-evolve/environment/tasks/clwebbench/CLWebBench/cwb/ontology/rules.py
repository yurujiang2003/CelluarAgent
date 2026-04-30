"""L3 rule objects: trigger predicate + effect + stacking semantics.

The rule engine is intentionally small. A ``Rule`` is:

    trigger :: RuleTrigger    # evaluated against a (shop_items, ctx) pair
    effect  :: RuleEffect     # how the breakdown should change when the
                              # trigger fires
    scope   :: 'shop' | 'cart' | 'order'
    stacking :: 'stackable' | 'exclusive'
    kind    :: 'coupon' | 'shop_promotion' | 'shipping'

Rules can be authored as YAML or built from the legacy JSON catalog
(``data/shopping/{coupons,shops}.json``) via :func:`build_rulebundle`.

Phase 2 parity contract: :func:`RuleBundle.apply` produces the exact
same ``breakdown`` dict that :func:`cwb.server.shopping.state.compute_price_breakdown`
produces for the same input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence


class RuleScope(str, Enum):
    SHOP = "shop"
    CART = "cart"
    ORDER = "order"


class RuleKind(str, Enum):
    COUPON = "coupon"
    SHOP_PROMOTION = "shop_promotion"
    SHIPPING = "shipping"


class EffectKind(str, Enum):
    SUBTRACT_FIXED = "subtract_fixed"
    WAIVE_SHIPPING = "waive_shipping"
    THRESHOLD_SUBTRACT = "threshold_subtract"
    APPLY_SHIPPING_FEE = "apply_shipping_fee"
    # PLUGIN delegates the discount computation to a named callable
    # registered via :func:`cwb.ontology.effect_plugins.register_effect`.
    # Used by coupons only (shop_promotion / shipping kinds still use the
    # four built-in enum values for backwards compatibility).
    PLUGIN = "plugin"


@dataclass(frozen=True)
class RuleEffect:
    kind: EffectKind
    amount: float | None = None
    threshold: float | None = None
    discount: float | None = None
    # Populated iff ``kind is EffectKind.PLUGIN``. The plugin is looked
    # up in :mod:`cwb.ontology.effect_plugins` and invoked with
    # ``plugin_params`` plus a read-only :class:`EffectContext`.
    plugin_name: str | None = None
    plugin_params: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RuleTrigger:
    """A lightweight expression used by :class:`Rule` to decide eligibility.

    The trigger is evaluated with three pieces of context:
      * ``candidate_items`` — items in the rule's scope (shop-subset or full cart)
      * ``shop``  — the shop dict for this scope (or None for cart/site coupons)
      * ``world`` — read-only world snapshot.

    Item filters (applied left-to-right; all must narrow to non-empty):

    * ``shop_ids``        — restrict to items whose shop_id is in this set
    * ``product_ids``     — restrict to items whose product_id is in this set
                            (legacy hard-coded scope; prefer ``item_scope``)
    * ``item_predicate``  — named L2 predicate (``(name, args)``)
    * ``item_scope``      — property description dict, matched via
                            :func:`cwb.evaluation.shopping_properties.item_satisfies`
                            so coupon scopes share vocabulary with task eval.
    """

    min_spend: float = 0.0
    shop_ids: tuple[int, ...] | None = None
    product_ids: tuple[int, ...] | None = None
    item_predicate: tuple[str, Mapping[str, Any]] | None = None
    item_scope: Mapping[str, Any] | None = None

    def matches(
        self,
        *,
        candidate_items: Sequence[Mapping[str, Any]],
        shop: Mapping[str, Any] | None,
    ) -> tuple[bool, list[Mapping[str, Any]]]:
        """Return (trigger_matches, relevant_items)."""
        from cwb.ontology.predicates import lookup

        relevant = list(candidate_items)
        if self.shop_ids is not None:
            relevant = [i for i in relevant if int(i.get("shop_id", -1)) in self.shop_ids]
        if self.product_ids is not None:
            relevant = [
                i for i in relevant if int(i.get("product_id", -1)) in self.product_ids
            ]
        if self.item_predicate is not None:
            pname, pargs = self.item_predicate
            pred = lookup(pname)
            if pred.family != "item":
                raise TypeError(
                    f"item_predicate must be an item predicate, got {pred.family!r}"
                )
            relevant = [i for i in relevant if pred(i, **(pargs or {}))]
        if self.item_scope:
            from cwb.evaluation.shopping_properties import item_satisfies
            relevant = [i for i in relevant if item_satisfies(i, dict(self.item_scope))]

        if not relevant:
            return False, []

        subtotal = sum(
            float(i.get("spec_price", i.get("price", 0.0)))
            * int(i.get("quantity", 1) or 1)
            for i in relevant
        )
        if subtotal < float(self.min_spend):
            return False, relevant
        return True, relevant


@dataclass(frozen=True)
class Rule:
    id: str
    kind: RuleKind
    scope: RuleScope
    trigger: RuleTrigger
    effect: RuleEffect
    stackable: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# RuleBundle — the interpreter
# ---------------------------------------------------------------------------


@dataclass
class RuleBundle:
    """A collection of rules keyed by id, with pricing + eligibility helpers.

    This is a thin, legacy-compatible interpreter; Phase 3 swaps
    ``compute_price_breakdown`` over to it. The important guarantee:

        RuleBundle.compute_breakdown(items, shop_map, applied_coupon_ids)
            ==  cwb.server.shopping.state.compute_price_breakdown(...)

    for every legacy catalog and every cart state.
    """

    rules: dict[str, Rule] = field(default_factory=dict)

    # -- construction -----------------------------------------------------

    def add(self, rule: Rule) -> None:
        if rule.id in self.rules:
            raise ValueError(f"duplicate rule id: {rule.id}")
        self.rules[rule.id] = rule

    def of_kind(self, kind: RuleKind) -> list[Rule]:
        return [r for r in self.rules.values() if r.kind == kind]

    # -- pricing ---------------------------------------------------------

    def compute_breakdown(
        self,
        items: Sequence[Mapping[str, Any]],
        shop_map: Mapping[int, Mapping[str, Any]],
        applied_coupon_ids: Sequence[str],
    ) -> dict:
        """Return a ``breakdown`` dict identical in shape to the legacy engine."""
        shop_groups: dict[int, list[Mapping[str, Any]]] = {}
        for item in items:
            shop_groups.setdefault(int(item["shop_id"]), []).append(item)

        shop_details: list[dict] = []
        subtotal_all = 0.0
        shipping_all = 0.0
        promo_discount_all = 0.0

        shop_promotions = self.of_kind(RuleKind.SHOP_PROMOTION)
        shipping_rules = self.of_kind(RuleKind.SHIPPING)

        for sid, group_items in shop_groups.items():
            shop = shop_map.get(sid, {})
            subtotal = sum(
                float(i.get("spec_price", i.get("price", 0.0)))
                * int(i.get("quantity", 1) or 1)
                for i in group_items
            )

            promo_discount = 0.0
            for rule in shop_promotions:
                if rule.trigger.shop_ids is not None and sid not in rule.trigger.shop_ids:
                    continue
                if rule.effect.kind is not EffectKind.THRESHOLD_SUBTRACT:
                    continue
                threshold = float(rule.effect.threshold or 0.0)
                if subtotal >= threshold:
                    promo_discount += float(rule.effect.discount or 0.0)

            after_promo = subtotal - promo_discount

            shipping = 0.0
            for rule in shipping_rules:
                if rule.trigger.shop_ids is not None and sid not in rule.trigger.shop_ids:
                    continue
                if rule.effect.kind is not EffectKind.APPLY_SHIPPING_FEE:
                    continue
                threshold = float(rule.effect.threshold or 0.0)
                if threshold > 0 and after_promo < threshold:
                    shipping = float(rule.effect.amount or 0.0)

            shop_details.append(
                {
                    "shop_id": sid,
                    "shop_name": shop.get("name", ""),
                    "subtotal": subtotal,
                    "promo_discount": promo_discount,
                    "shipping": shipping,
                }
            )
            subtotal_all += subtotal
            promo_discount_all += promo_discount
            shipping_all += shipping

        shop_subtotals = {
            detail["shop_id"]: float(detail["subtotal"]) for detail in shop_details
        }
        coupon_discount, waived_shop_ids = self._apply_coupons(
            applied_coupon_ids,
            items,
            shop_groups,
            shop_subtotals=shop_subtotals,
            shipping_subtotal=shipping_all,
        )

        if waived_shop_ids:
            shipping_reduction = 0.0
            for detail in shop_details:
                if detail["shop_id"] in waived_shop_ids and detail["shipping"] > 0:
                    shipping_reduction += detail["shipping"]
                    detail["shipping"] = 0.0
            shipping_all = round(max(shipping_all - shipping_reduction, 0), 2)

        final = subtotal_all - promo_discount_all + shipping_all - coupon_discount
        final = round(max(final, 0), 2)

        return {
            "shops": shop_details,
            "subtotal": round(subtotal_all, 2),
            "promo_discount": round(promo_discount_all, 2),
            "shipping": round(shipping_all, 2),
            "coupon_discount": round(coupon_discount, 2),
            "final_price": final,
        }

    # -- coupon logic (kept public for evaluator) ------------------------

    def evaluate_coupon_eligibility(
        self,
        coupon_id: str,
        items: Sequence[Mapping[str, Any]],
    ) -> tuple[bool, list[Mapping[str, Any]]]:
        rule = self.rules.get(coupon_id)
        if rule is None or rule.kind is not RuleKind.COUPON:
            return False, []
        matches, relevant = rule.trigger.matches(candidate_items=items, shop=None)
        return matches, relevant

    def maximal_eligible_discount(
        self,
        items: Sequence[Mapping[str, Any]],
        candidate_coupon_ids: Iterable[str] | None = None,
    ) -> tuple[float, list[str]]:
        """Greatest total fixed discount achievable for *items*, honoring stacking.

        Used by Phase 4 evaluator ``best_possible_discount`` checks.
        """
        candidates = (
            list(candidate_coupon_ids)
            if candidate_coupon_ids is not None
            else [r.id for r in self.of_kind(RuleKind.COUPON)]
        )
        eligible: list[Rule] = []
        for cid in candidates:
            rule = self.rules.get(cid)
            if rule is None or rule.kind is not RuleKind.COUPON:
                continue
            ok, _ = rule.trigger.matches(candidate_items=items, shop=None)
            if ok:
                eligible.append(rule)

        def _fixed_discount(rule: Rule) -> float:
            if rule.effect.kind is EffectKind.SUBTRACT_FIXED:
                return float(rule.effect.amount or 0.0)
            return 0.0

        non_stackable = [r for r in eligible if not r.stackable]
        stackable = [r for r in eligible if r.stackable]

        best_total = sum(_fixed_discount(r) for r in stackable)
        best_set = [r.id for r in stackable]

        for rule in non_stackable:
            total = _fixed_discount(rule)
            if total > best_total:
                best_total = total
                best_set = [rule.id]
        return best_total, best_set

    # -- internals --------------------------------------------------------

    def _apply_coupons(
        self,
        applied_coupon_ids: Sequence[str],
        items: Sequence[Mapping[str, Any]],
        shop_groups: Mapping[int, Sequence[Mapping[str, Any]]],
        *,
        shop_subtotals: Mapping[int, float] | None = None,
        shipping_subtotal: float = 0.0,
    ) -> tuple[float, set[int]]:
        eligible: list[tuple[Rule, list[Mapping[str, Any]]]] = []
        for cid in applied_coupon_ids:
            rule = self.rules.get(cid)
            if rule is None or rule.kind is not RuleKind.COUPON:
                continue
            ok, relevant = rule.trigger.matches(candidate_items=items, shop=None)
            if ok:
                eligible.append((rule, relevant))

        non_stackable = [entry for entry in eligible if not entry[0].stackable]
        if non_stackable:
            eligible = [non_stackable[0]]

        total_discount = 0.0
        waived_shop_ids: set[int] = set()
        for rule, relevant in eligible:
            if rule.effect.kind is EffectKind.SUBTRACT_FIXED:
                total_discount += float(rule.effect.amount or 0.0)
            elif rule.effect.kind is EffectKind.WAIVE_SHIPPING:
                waived_shop_ids.update(
                    int(item["shop_id"])
                    for item in relevant
                    if int(item["shop_id"]) in shop_groups
                )
            elif rule.effect.kind is EffectKind.PLUGIN:
                from cwb.ontology.effect_plugins import (
                    EffectContext,
                    apply_effect,
                )

                target_subtotal = sum(
                    float(i.get("spec_price", i.get("price", 0.0)))
                    * int(i.get("quantity", 1) or 1)
                    for i in relevant
                )
                ctx = EffectContext(
                    target_items=tuple(relevant),
                    target_subtotal=float(target_subtotal),
                    all_items=tuple(items),
                    shop_subtotals=dict(shop_subtotals or {}),
                    shipping_subtotal=float(shipping_subtotal or 0.0),
                    shop_ids_in_scope=frozenset(
                        int(item["shop_id"])
                        for item in relevant
                        if int(item["shop_id"]) in shop_groups
                    ),
                )
                result = apply_effect(
                    rule.effect.plugin_name or "",
                    ctx,
                    rule.effect.plugin_params or {},
                )
                total_discount += result.item_discount
                waived_shop_ids.update(result.waive_shop_shipping)
        return total_discount, waived_shop_ids


# ---------------------------------------------------------------------------
# Adapters from legacy JSON catalog
# ---------------------------------------------------------------------------


def build_rulebundle(
    shops: Sequence[Mapping[str, Any]],
    coupons: Sequence[Mapping[str, Any]],
) -> RuleBundle:
    bundle = RuleBundle()

    for shop in shops:
        sid = int(shop["id"])
        for idx, promo in enumerate(shop.get("promotions") or []):
            if promo.get("type") != "full_reduction":
                continue
            bundle.add(
                Rule(
                    id=f"shop_promo:{sid}:{idx}",
                    kind=RuleKind.SHOP_PROMOTION,
                    scope=RuleScope.SHOP,
                    trigger=RuleTrigger(shop_ids=(sid,)),
                    effect=RuleEffect(
                        kind=EffectKind.THRESHOLD_SUBTRACT,
                        threshold=float(promo.get("threshold", 0.0)),
                        discount=float(promo.get("discount", 0.0)),
                    ),
                    stackable=True,
                    metadata={"source": "shop.promotions", "shop_id": sid},
                )
            )
        threshold = float(shop.get("free_shipping_threshold") or 0.0)
        if threshold > 0:
            bundle.add(
                Rule(
                    id=f"shop_ship:{sid}",
                    kind=RuleKind.SHIPPING,
                    scope=RuleScope.SHOP,
                    trigger=RuleTrigger(shop_ids=(sid,)),
                    effect=RuleEffect(
                        kind=EffectKind.APPLY_SHIPPING_FEE,
                        threshold=threshold,
                        amount=float(shop.get("shipping_fee") or 0.0),
                    ),
                    stackable=True,
                    metadata={"source": "shop.free_shipping_threshold"},
                )
            )

    for coupon in coupons:
        cid = coupon["id"]
        plugin_name = coupon.get("effect_plugin")
        if plugin_name:
            plugin_params = coupon.get("effect_params") or {}
            if not isinstance(plugin_params, Mapping):
                raise ValueError(
                    f"coupon {cid!r}: effect_params must be a mapping, "
                    f"got {type(plugin_params).__name__}"
                )
            # Validate the plugin name up-front so mis-typed config fails
            # loudly at bundle-build time rather than at pricing time.
            from cwb.ontology.effect_plugins import lookup_effect as _lookup

            _lookup(str(plugin_name))
            effect = RuleEffect(
                kind=EffectKind.PLUGIN,
                plugin_name=str(plugin_name),
                plugin_params=dict(plugin_params),
            )
        else:
            dtype = coupon.get("discount_type", "fixed")
            if dtype == "fixed":
                effect = RuleEffect(
                    kind=EffectKind.SUBTRACT_FIXED,
                    amount=float(coupon.get("discount_value", 0.0)),
                )
            elif dtype == "shipping_waiver":
                effect = RuleEffect(kind=EffectKind.WAIVE_SHIPPING)
            else:
                continue
        shop_ids = coupon.get("applicable_shop_ids")
        product_ids = coupon.get("applicable_product_ids")
        item_scope = coupon.get("item_scope")
        if item_scope is not None and not isinstance(item_scope, Mapping):
            raise ValueError(
                f"coupon {cid!r}: item_scope must be a property description dict, "
                f"got {type(item_scope).__name__}"
            )
        trigger = RuleTrigger(
            min_spend=float(coupon.get("min_spend", 0.0) or 0.0),
            shop_ids=tuple(int(s) for s in shop_ids) if shop_ids is not None else None,
            product_ids=tuple(int(p) for p in product_ids) if product_ids is not None else None,
            item_scope=dict(item_scope) if item_scope is not None else None,
        )
        bundle.add(
            Rule(
                id=cid,
                kind=RuleKind.COUPON,
                scope=RuleScope.CART,
                trigger=trigger,
                effect=effect,
                stackable=bool(coupon.get("stackable", True)),
                metadata={
                    "source": "coupons.json",
                    "claim_method": coupon.get("claim_method", "direct"),
                    "name": coupon.get("name", ""),
                },
            )
        )

    return bundle


__all__ = [
    "Rule",
    "RuleBundle",
    "RuleEffect",
    "RuleKind",
    "RuleScope",
    "RuleTrigger",
    "EffectKind",
    "build_rulebundle",
]
