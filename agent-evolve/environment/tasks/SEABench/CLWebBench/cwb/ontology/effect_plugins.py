"""Open-ended effect plugins for coupons.

The four built-in :class:`~cwb.ontology.rules.RuleEffect` kinds
(``SUBTRACT_FIXED``, ``WAIVE_SHIPPING``, ``THRESHOLD_SUBTRACT``,
``APPLY_SHIPPING_FEE``) cover most site-wide / shop-level / shipping
promotions. For richer coupon mechanics (percent off, tiered subtract,
buy-M-get-N, item-scoped free-shipping, etc.) this module exposes a
lightweight plugin registry:

* Each plugin is a callable ``(ctx, params) -> EffectResult`` registered
  under a stable name via :func:`register_effect`.
* Coupons opt into the plugin path by declaring
  ``effect_plugin: <name>`` and ``effect_params: {...}`` in
  ``data/shopping/coupons.json``. Coupons that keep the legacy
  ``discount_type`` continue to flow through the existing
  :class:`RuleEffect` kind path unchanged.
* The :func:`apply_effect` dispatcher enforces framework-level
  invariants on every return value (discount is clamped to the target
  subtotal, shipping discount never exceeds the shipping bill, free
  units are non-negative), so a buggy plugin cannot produce a negative
  final price.

Design goals:

* **Open-set extension** — adding a new mechanic is a 10-line plugin
  plus one JSON entry; no other file in the evaluator changes.
* **Scope first, logic second** — the trigger (``RuleTrigger`` +
  ``item_scope``) is still how a coupon targets items. Plugins only
  compute the *discount amount* once the targeted items are known.
* **Conservatism** — plugins are read-only over the context; they
  return a dataclass that the framework then aggregates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class EffectContext:
    """Read-only view of the order that a plugin may query.

    Attributes:
        target_items: items in this coupon's scope (after ``RuleTrigger``
            filtering). This is the subset the plugin is allowed to
            discount.
        target_subtotal: the pre-discount subtotal of ``target_items``.
        all_items: the full basket, useful for cross-scope rules (e.g.
            "free shipping when total ≥ $X" even though the discount
            applies to shipping alone).
        shop_subtotals: per-shop subtotal of ``all_items`` before any
            discount, keyed by shop_id.
        shipping_subtotal: total shipping charged across shops before
            any waiver.
        shop_ids_in_scope: the set of shop_ids that contain at least one
            ``target_items`` entry.
    """

    target_items: tuple[Mapping[str, Any], ...]
    target_subtotal: float
    all_items: tuple[Mapping[str, Any], ...]
    shop_subtotals: Mapping[int, float]
    shipping_subtotal: float
    shop_ids_in_scope: frozenset[int]


@dataclass(frozen=True)
class EffectResult:
    """What a plugin tells the framework to do.

    Attributes:
        item_discount: amount to subtract from the basket subtotal.
            Clamped to ``[0, target_subtotal]`` by :func:`apply_effect`.
        waive_shop_shipping: shop_ids whose shipping fee the plugin
            wants zeroed. Effectively a structured replacement for the
            legacy ``WAIVE_SHIPPING`` effect kind.
        note: optional short string for diagnostics; the framework
            surfaces it in breakdown messages but does not use it for
            arithmetic.
    """

    item_discount: float = 0.0
    waive_shop_shipping: frozenset[int] = field(default_factory=frozenset)
    note: str = ""


PluginFn = Callable[[EffectContext, Mapping[str, Any]], EffectResult]


_REGISTRY: dict[str, PluginFn] = {}


def register_effect(name: str) -> Callable[[PluginFn], PluginFn]:
    """Decorator: register ``fn`` as the effect plugin named ``name``.

    Raises :class:`ValueError` if the name is already taken (plugins
    are expected to be declared statically at import time).
    """

    def decorator(fn: PluginFn) -> PluginFn:
        if name in _REGISTRY:
            raise ValueError(f"effect plugin {name!r} already registered")
        _REGISTRY[name] = fn
        return fn

    return decorator


def lookup_effect(name: str) -> PluginFn:
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown effect plugin: {name!r} "
            f"(registered: {sorted(_REGISTRY)})"
        )
    return _REGISTRY[name]


def registered_effect_names() -> list[str]:
    """Snapshot list of currently registered plugin names (for docs / contracts)."""
    return sorted(_REGISTRY)


def apply_effect(
    name: str,
    ctx: EffectContext,
    params: Mapping[str, Any],
) -> EffectResult:
    """Invoke a plugin and enforce framework invariants on its output."""
    plugin = lookup_effect(name)
    raw = plugin(ctx, params or {})

    item_discount = max(0.0, min(float(raw.item_discount or 0.0), ctx.target_subtotal))
    waived = frozenset(int(sid) for sid in (raw.waive_shop_shipping or ()))

    return EffectResult(
        item_discount=round(item_discount, 2),
        waive_shop_shipping=waived,
        note=str(raw.note or ""),
    )


# ---------------------------------------------------------------------------
# Built-in plugins
# ---------------------------------------------------------------------------
#
# Each plugin is intentionally small (< 15 lines). Adding a new promotion
# mechanic in the future should only require:
#   1. writing a new ``@register_effect("<name>") def _fn(ctx, params)``
#   2. authoring a coupon in ``data/shopping/coupons.json`` that references it
#
# No other file needs editing.


@register_effect("percent_off")
def _percent_off(ctx: EffectContext, params: Mapping[str, Any]) -> EffectResult:
    """Fractional discount on the target subtotal, optionally capped.

    Params:
        percent: discount rate in 0..100 (required).
        max_discount: optional upper bound on the discount amount.
    """
    percent = float(params.get("percent", 0.0)) / 100.0
    if percent <= 0:
        return EffectResult()
    raw = ctx.target_subtotal * percent
    cap = float(params.get("max_discount", float("inf")))
    return EffectResult(
        item_discount=min(raw, cap),
        note=f"percent_off {params.get('percent')}%",
    )


@register_effect("tiered_subtract")
def _tiered_subtract(
    ctx: EffectContext, params: Mapping[str, Any]
) -> EffectResult:
    """Stepwise fixed discount by spend tier.

    Params:
        tiers: list of ``{threshold: float, discount: float}``; the
            highest threshold still met by ``target_subtotal`` is used.
    """
    tiers: Sequence[Mapping[str, Any]] = params.get("tiers") or []
    best = 0.0
    matched_threshold: float | None = None
    for tier in sorted(tiers, key=lambda t: float(t["threshold"])):
        if ctx.target_subtotal >= float(tier["threshold"]):
            best = float(tier["discount"])
            matched_threshold = float(tier["threshold"])
    note = (
        f"tiered_subtract ≥${matched_threshold:.0f}" if matched_threshold is not None else ""
    )
    return EffectResult(item_discount=best, note=note)


@register_effect("buy_m_get_n_cheapest_free")
def _buy_m_get_n(
    ctx: EffectContext, params: Mapping[str, Any]
) -> EffectResult:
    """Buy M, get N cheapest in-scope units free.

    Items are flattened by quantity and sorted by unit price; the
    cheapest ``n`` per ``m+n``-sized group are discounted.

    Params:
        m: units that must be purchased at full price (>= 1).
        n: units that become free per group (>= 1).
    """
    m = int(params.get("m", 1) or 0)
    n = int(params.get("n", 1) or 0)
    group = m + n
    if m <= 0 or n <= 0 or group <= 0:
        return EffectResult()
    units: list[float] = []
    for item in ctx.target_items:
        price = float(item.get("spec_price", item.get("price", 0.0)) or 0.0)
        qty = int(item.get("quantity", 1) or 1)
        units.extend([price] * qty)
    if len(units) < group:
        return EffectResult()
    units.sort()
    groups = len(units) // group
    free_amount = sum(units[: groups * n])
    return EffectResult(
        item_discount=free_amount,
        note=f"buy_{m}_get_{n}_free (×{groups})",
    )


@register_effect("free_shipping_in_scope")
def _free_shipping_in_scope(
    ctx: EffectContext, params: Mapping[str, Any]
) -> EffectResult:
    """Waive shipping for every shop that contains at least one in-scope item.

    Equivalent to the legacy ``WAIVE_SHIPPING`` effect, but expressible
    without a dedicated ``RuleEffect`` kind. Useful when a site-wide
    coupon should waive shipping only for shops that sell matching
    items (e.g. "free shipping on any eco-friendly product").

    Params:
        min_spend: optional extra gate on ``target_subtotal``; if the
            target subtotal is below this, no waiver applies.
    """
    min_spend = float(params.get("min_spend", 0.0) or 0.0)
    if ctx.target_subtotal < min_spend:
        return EffectResult()
    return EffectResult(
        waive_shop_shipping=ctx.shop_ids_in_scope,
        note="free_shipping_in_scope",
    )


__all__ = [
    "EffectContext",
    "EffectResult",
    "PluginFn",
    "apply_effect",
    "lookup_effect",
    "register_effect",
    "registered_effect_names",
]
