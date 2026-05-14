"""Property-based predicates for shopping evaluation.

This module centralises the logic that checks whether a product, cart item,
wishlist entry, or order satisfies a declarative *property description*.
Evaluators in ``cwb/evaluation/shopping.py`` call these predicates instead of
pinning evaluation to specific ``product_id`` / ``coupon_id`` / ``order_id``
values.

A *property description* is a plain dictionary. Supported keys:

    category            : str               - category slug the item must have
    category_any        : list[str]         - item's category must be one of these
    condition           : str               - e.g. "new" / "refurbished"
    condition_not_any   : list[str]
    feature_tags_any    : list[str]
    feature_tags_all    : list[str]
    feature_tags_not_any: list[str]
    delivery_methods_any / _all / _not_any
    comparison_attributes : list[{attribute, operator, value}]
    compatibility_tags_any / _all / _not_any
    shop_profile_tags_any / _all / _not_any
    shop_rating_gte     : float
    shop_verified       : bool
    shipping_days_lte   : int
    spec_price_lte      : float     # per-unit spec price
    spec_price_gte      : float
    spec_label          : str
    quantity            : int       # exact
    quantity_gte        : int
    quantity_lte        : int
    selected            : bool      # for cart/wishlist state
    price_lte / price_gte           # legacy alias for spec_price

Order-scope extras (used by ``filter_orders_by_description``):

    fulfillment_status  : str
    fulfillment_status_any : list[str]
    has_after_sales     : bool
    after_sales_type_any : list[str]
    after_sales_status_any : list[str]
    contains_product_matching : <product description>
    contains_products   : list[<product description>]   # each must be matched by a distinct item
    all_items_match     : <product description>         # every item must satisfy
    not_contains_product_matching : <product description>
    checkout_mode       : str
    items_count_eq / _ge
    distinct_shop_count_eq / _le / _ge
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


def _as_set(values: Any) -> set:
    if values is None:
        return set()
    if isinstance(values, (list, tuple, set, frozenset)):
        return set(values)
    return {values}


def _get_spec(item: dict) -> dict:
    """Return the selected / resolved spec mapping from an item-like dict."""
    if "specs" in item and isinstance(item["specs"], list):
        # raw product: pick matching spec by label if provided elsewhere
        for spec in item["specs"]:
            if spec.get("label") == item.get("spec_label"):
                return spec
        return item["specs"][0] if item["specs"] else {}
    return {}


def _spec_price(item: dict) -> float | None:
    if "spec_price" in item:
        return float(item["spec_price"])
    if "price" in item and not isinstance(item["price"], str):
        return float(item["price"])
    specs = item.get("specs")
    if isinstance(specs, list) and specs:
        label = item.get("spec_label")
        for spec in specs:
            if label is None or spec.get("label") == label:
                if "price" in spec:
                    return float(spec["price"])
        if "price" in specs[0]:
            return float(specs[0]["price"])
    if "base_price" in item:
        return float(item["base_price"])
    return None


def _compare(actual: Any, op: str, expected: Any) -> bool:
    if op == "==":
        return actual == expected
    if op == "!=":
        return actual != expected
    if op == ">=":
        return actual is not None and actual >= expected
    if op == "<=":
        return actual is not None and actual <= expected
    if op == ">":
        return actual is not None and actual > expected
    if op == "<":
        return actual is not None and actual < expected
    if op == "contains_any":
        return bool(_as_set(actual).intersection(_as_set(expected)))
    if op == "contains_all":
        return _as_set(expected).issubset(_as_set(actual))
    if op == "not_contains_any":
        return not _as_set(actual).intersection(_as_set(expected))
    return False


def describe_mismatch(item: dict, description: dict) -> str | None:
    """Return a short human-readable reason the item fails, or None if it matches."""
    for key, expected in description.items():
        actual = _extract(item, key)
        if not _key_passes(key, actual, expected, item):
            label = item.get("name") or item.get("product_name") or f"product_id={item.get('product_id')}"
            return f"{label}: {key}={actual!r} fails {expected!r}"
    return None


def _extract(item: dict, key: str) -> Any:
    """Pull the field an `item` should compare against, for a given description key."""
    base = {
        "category": "category",
        "category_any": "category",
        "condition": "condition",
        "condition_not_any": "condition",
        "feature_tags_any": "feature_tags",
        "feature_tags_all": "feature_tags",
        "feature_tags_not_any": "feature_tags",
        "delivery_methods_any": "delivery_methods",
        "delivery_methods_all": "delivery_methods",
        "delivery_methods_not_any": "delivery_methods",
        "compatibility_tags_any": "compatibility_tags",
        "compatibility_tags_all": "compatibility_tags",
        "compatibility_tags_not_any": "compatibility_tags",
        "shipping_days_lte": "shipping_days",
        "spec_label": "spec_label",
    }
    if key in base:
        return item.get(base[key])
    # Shop-level keys come from an attached _shop mapping on the item.
    if key in {"shop_profile_tags_any", "shop_profile_tags_all", "shop_profile_tags_not_any"}:
        shop = item.get("_shop") or {}
        return shop.get("_profile_tags", [])
    if key == "shop_rating_gte":
        shop = item.get("_shop") or {}
        return shop.get("rating")
    if key == "shop_verified":
        shop = item.get("_shop") or {}
        return shop.get("verified")
    if key == "shop_fulfillment_rate_gte":
        shop = item.get("_shop") or {}
        return shop.get("fulfillment_rate")
    if key in {"spec_price_lte", "spec_price_gte", "price_lte", "price_gte"}:
        return _spec_price(item)
    if key == "comparison_attributes":
        return item.get("comparison_attributes", {})
    if key in {"quantity", "quantity_gte", "quantity_lte"}:
        return item.get("quantity", 1)
    if key == "selected":
        return item.get("selected", True)
    return None


def _key_passes(key: str, actual: Any, expected: Any, item: dict) -> bool:
    # Simple-op shortcuts
    if key == "category":
        return actual == expected
    if key == "category_any":
        return actual in _as_set(expected)
    if key == "condition":
        return (actual or "new") == expected
    if key == "condition_not_any":
        return (actual or "new") not in _as_set(expected)
    if key == "feature_tags_any":
        return bool(_as_set(actual).intersection(_as_set(expected)))
    if key == "feature_tags_all":
        return _as_set(expected).issubset(_as_set(actual))
    if key == "feature_tags_not_any":
        return not _as_set(actual).intersection(_as_set(expected))
    if key == "delivery_methods_any":
        return bool(_as_set(actual).intersection(_as_set(expected)))
    if key == "delivery_methods_all":
        return _as_set(expected).issubset(_as_set(actual))
    if key == "delivery_methods_not_any":
        return not _as_set(actual).intersection(_as_set(expected))
    if key == "compatibility_tags_any":
        return bool(_as_set(actual).intersection(_as_set(expected)))
    if key == "compatibility_tags_all":
        return _as_set(expected).issubset(_as_set(actual))
    if key == "compatibility_tags_not_any":
        return not _as_set(actual).intersection(_as_set(expected))
    if key == "shipping_days_lte":
        return actual is not None and actual <= expected
    if key == "spec_price_lte" or key == "price_lte":
        return actual is not None and actual <= expected
    if key == "spec_price_gte" or key == "price_gte":
        return actual is not None and actual >= expected
    if key == "spec_label":
        return actual == expected
    if key == "quantity":
        return actual == expected
    if key == "quantity_gte":
        return actual is not None and actual >= expected
    if key == "quantity_lte":
        return actual is not None and actual <= expected
    if key == "selected":
        return bool(actual) == bool(expected)
    if key == "comparison_attributes":
        constraints = expected if isinstance(expected, list) else [expected]
        attrs = actual if isinstance(actual, dict) else {}
        for constraint in constraints:
            attribute = constraint.get("attribute")
            op = constraint.get("operator")
            value = constraint.get("value")
            if not _compare(attrs.get(attribute), op, value):
                return False
        return True
    if key == "shop_profile_tags_any":
        return bool(_as_set(actual).intersection(_as_set(expected)))
    if key == "shop_profile_tags_all":
        return _as_set(expected).issubset(_as_set(actual))
    if key == "shop_profile_tags_not_any":
        return not _as_set(actual).intersection(_as_set(expected))
    if key == "shop_rating_gte":
        return actual is not None and actual >= expected
    if key == "shop_verified":
        return bool(actual) == bool(expected)
    if key == "shop_fulfillment_rate_gte":
        return actual is not None and actual >= expected
    # Unknown keys: treat as failing description so mistakes don't silently pass.
    return False


def item_satisfies(item: dict, description: dict) -> bool:
    """Return True iff every constraint in ``description`` passes for ``item``.

    ``item`` is expected to be a cart/order item dict with (optionally) an attached
    ``_shop`` mapping for shop-level checks.
    """
    return describe_mismatch(item, description) is None


def items_all_satisfy(items: list[dict], description: dict) -> tuple[bool, str]:
    if not items:
        return False, "No items to evaluate"
    for item in items:
        reason = describe_mismatch(item, description)
        if reason is not None:
            return False, reason
    return True, ""


def items_any_satisfy(items: list[dict], description: dict) -> bool:
    return any(item_satisfies(item, description) for item in items)


def items_none_satisfy(items: list[dict], description: dict) -> tuple[bool, str]:
    for item in items:
        if item_satisfies(item, description):
            label = item.get("name") or item.get("product_name") or f"product_id={item.get('product_id')}"
            return False, f"Forbidden item present: {label}"
    return True, ""


# ----- Order-level matching helpers -----

def _items_cover_descriptions(items: list[dict], descriptions: list[dict]) -> bool:
    """Return True iff each description can be matched to a distinct item."""
    if not descriptions:
        return True

    def _search(idx: int, remaining: list[dict]) -> bool:
        if idx >= len(descriptions):
            return True
        desc = descriptions[idx]
        for item_idx, item in enumerate(remaining):
            if item_satisfies(item, desc):
                next_items = remaining[:item_idx] + remaining[item_idx + 1:]
                if _search(idx + 1, next_items):
                    return True
        return False

    return _search(0, list(items))


# ----- Order-level filter -----

def order_satisfies_order_spec(order: dict, spec: dict) -> bool:
    for key, expected in spec.items():
        if key == "fulfillment_status":
            if order.get("fulfillment_status") != expected:
                return False
        elif key == "fulfillment_status_any":
            if order.get("fulfillment_status") not in _as_set(expected):
                return False
        elif key == "has_after_sales":
            has_any = bool(order.get("after_sales_requests"))
            if bool(expected) != has_any:
                return False
        elif key == "after_sales_type_any":
            reqs = order.get("after_sales_requests", [])
            types = {r.get("type") for r in reqs}
            if not types.intersection(_as_set(expected)):
                return False
        elif key == "after_sales_status_any":
            reqs = order.get("after_sales_requests", [])
            statuses = {r.get("status") for r in reqs}
            if not statuses.intersection(_as_set(expected)):
                return False
        elif key == "checkout_mode":
            if order.get("checkout_mode") != expected:
                return False
        elif key == "contains_product_matching":
            items = _attach_shops(order.get("items", []), order.get("_shop_map", {}))
            if not items_any_satisfy(items, expected):
                return False
        elif key == "contains_products":
            items = _attach_shops(order.get("items", []), order.get("_shop_map", {}))
            if not isinstance(expected, list) or not _items_cover_descriptions(items, expected):
                return False
        elif key == "all_items_match":
            items = _attach_shops(order.get("items", []), order.get("_shop_map", {}))
            ok, _msg = items_all_satisfy(items, expected)
            if not ok:
                return False
        elif key == "not_contains_product_matching":
            items = _attach_shops(order.get("items", []), order.get("_shop_map", {}))
            if items_any_satisfy(items, expected):
                return False
        elif key == "final_price_lte":
            fp = order.get("final_price")
            if fp is None or fp > expected:
                return False
        elif key == "final_price_gte":
            fp = order.get("final_price")
            if fp is None or fp < expected:
                return False
        elif key == "items_count_eq":
            total_qty = sum(item.get("quantity", 1) for item in order.get("items", []))
            if total_qty != expected:
                return False
        elif key == "items_count_ge":
            total_qty = sum(item.get("quantity", 1) for item in order.get("items", []))
            if total_qty < expected:
                return False
        elif key == "distinct_shop_count_eq":
            distinct = len({item.get("shop_id") for item in order.get("items", []) if item.get("shop_id") is not None})
            if distinct != expected:
                return False
        elif key == "distinct_shop_count_le":
            distinct = len({item.get("shop_id") for item in order.get("items", []) if item.get("shop_id") is not None})
            if distinct > expected:
                return False
        elif key == "distinct_shop_count_ge":
            distinct = len({item.get("shop_id") for item in order.get("items", []) if item.get("shop_id") is not None})
            if distinct < expected:
                return False
        elif key == "placed_after":
            if not _order_placed_after(order, expected):
                return False
        elif key == "placed_before":
            if not _order_placed_before(order, expected):
                return False
        else:
            # Unknown key: treat as failing to prevent silent passes.
            return False
    return True


def _parse_iso(value: Any) -> Any:
    """Best-effort ISO-8601 parse: returns a ``datetime`` or ``None``."""
    if value is None:
        return None
    from datetime import datetime

    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _order_placed_after(order: dict, cutoff: Any) -> bool:
    placed = _parse_iso(order.get("placed_at_iso"))
    target = _parse_iso(cutoff)
    if placed is None or target is None:
        return False
    return placed > target


def _order_placed_before(order: dict, cutoff: Any) -> bool:
    placed = _parse_iso(order.get("placed_at_iso"))
    target = _parse_iso(cutoff)
    if placed is None or target is None:
        return False
    return placed < target


def filter_orders_by_description(order_history: list[dict], spec: dict) -> list[dict]:
    return [order for order in order_history if order_satisfies_order_spec(order, spec)]


def _attach_shops(items: list[dict], shop_map: dict) -> list[dict]:
    out = []
    for item in items:
        if "_shop" in item:
            out.append(item)
            continue
        new_item = dict(item)
        shop_id = new_item.get("shop_id")
        if shop_id is not None and shop_id in shop_map:
            new_item["_shop"] = shop_map[shop_id]
        out.append(new_item)
    return out


def attach_shops(items: list[dict], shop_map: dict) -> list[dict]:
    return _attach_shops(items, shop_map)


# ----- Coupon optimality -----


@dataclass(frozen=True)
class BestPricePlan:
    final_price: float
    applied_coupon_ids: tuple[str, ...]
    coupon_count: int
    breakdown: dict

def applicable_coupons(
    items: list[dict],
    all_coupons: list[dict],
    claimed_coupon_ids: Iterable[str] | None = None,
) -> list[dict]:
    """Return coupons whose static conditions (scope / min_spend) are actually met by this order.

    ``claimed_coupon_ids`` is optional; if given, only coupons the agent has
    already claimed (or that are auto-available, i.e. claim_method='direct')
    are considered applicable -- matching real-site behaviour where you have
    to claim before you can apply. If ``None``, all coupons are considered.
    """
    claim_filter = None
    if claimed_coupon_ids is not None:
        claim_filter = set(claimed_coupon_ids)
    applicable: list[dict] = []
    for c in all_coupons:
        if claim_filter is not None:
            if c.get("id") not in claim_filter and c.get("claim_method") not in (None, "direct"):
                continue
        relevant = _coupon_relevant(c, items)
        if not relevant:
            continue
        subtotal = sum(
            it.get("spec_price", it.get("price", 0)) * it.get("quantity", 1)
            for it in relevant
        )
        if c.get("min_spend", 0) > subtotal:
            continue
        applicable.append(c)
    return applicable


def claimable_coupons_for_state(
    all_coupons: list[dict],
    server_state: dict,
) -> list[dict]:
    """Return coupons the shopper could legitimately claim in the current state.

    This is intentionally broader than ``claimed_coupons``:

    - already claimed coupons remain available;
    - ``direct`` coupons are always claimable;
    - ``follow`` / ``member`` coupons become claimable once the corresponding
      shop engagement state has been reached.

    The evaluator uses this to judge "use every coupon that legitimately
    applies" tasks without over-requiring coupons that are still locked behind
    unmet follow/member prerequisites.
    """
    claimed = set(server_state.get("claimed_coupons", []))
    last_order = server_state.get("last_order") or {}
    claimed.update(last_order.get("applied_coupons", []))
    followed = set(server_state.get("followed_shops", []))
    member_shops = set(server_state.get("member_shops", []))

    claimable: list[dict] = []
    seen_ids: set[str] = set()
    for coupon in all_coupons:
        cid = coupon.get("id")
        if not cid or cid in seen_ids:
            continue
        method = coupon.get("claim_method", "direct")
        shop_id = coupon.get("shop_id")
        unlocked = False
        if cid in claimed:
            unlocked = True
        elif method in (None, "direct"):
            unlocked = True
        elif method == "follow" and shop_id in followed:
            unlocked = True
        elif method == "member" and shop_id in member_shops:
            unlocked = True
        if unlocked:
            claimable.append(coupon)
            seen_ids.add(cid)
    return claimable


def best_price_plan(
    items: list[dict],
    shop_map: dict[int, dict],
    all_coupons: list[dict],
    *,
    claimed_coupon_ids: Iterable[str] | None = None,
) -> BestPricePlan:
    """Return the cheapest reachable checkout plan for the given basket.

    The result optimizes first for `final_price`, then for `coupon_count` as a
    deterministic tie-break. This gives the evaluator one shared primitive for:

    - "use every legitimate coupon on this basket" checks; and
    - "among all satisfying candidates, compare the true cheapest final price"
      checks.
    """
    from cwb.server.shopping.state import compute_price_breakdown

    eligible = applicable_coupons(
        items,
        all_coupons,
        claimed_coupon_ids=claimed_coupon_ids,
    )
    base_breakdown = compute_price_breakdown(items, shop_map, [])
    best = BestPricePlan(
        final_price=float(base_breakdown.get("final_price", 0.0)),
        applied_coupon_ids=(),
        coupon_count=0,
        breakdown=base_breakdown,
    )
    if not eligible:
        return best

    stackables = [coupon for coupon in eligible if coupon.get("stackable", True)]
    non_stackables = [coupon for coupon in eligible if not coupon.get("stackable", True)]

    def _iterate_subsets(pool: list[dict]):
        n = len(pool)
        for mask in range(1 << n):
            yield [pool[i] for i in range(n) if mask & (1 << i)]

    for solo in [None, *non_stackables]:
        for stack_subset in _iterate_subsets(stackables):
            combo = list(stack_subset)
            if solo is not None:
                combo.append(solo)
            if not combo:
                continue
            coupon_ids = tuple(coupon["id"] for coupon in combo if "id" in coupon)
            breakdown = compute_price_breakdown(items, shop_map, combo)
            candidate_final = float(breakdown.get("final_price", 0.0))
            candidate_count = len(coupon_ids)
            if candidate_final < best.final_price - 1e-6 or (
                abs(candidate_final - best.final_price) <= 1e-6
                and candidate_count > best.coupon_count
            ):
                best = BestPricePlan(
                    final_price=candidate_final,
                    applied_coupon_ids=coupon_ids,
                    coupon_count=candidate_count,
                    breakdown=breakdown,
                )
    return best


def _coupon_relevant(coupon: dict, items: list[dict]) -> list[dict]:
    """Items in the basket that fall under this coupon's scope.

    Supports four scope dimensions, each optional:

    * ``applicable_shop_ids``    — hard id-set restriction on shops
    * ``applicable_product_ids`` — hard id-set restriction on products (legacy)
    * ``item_scope``             — property description dict evaluated via
                                   :func:`item_satisfies`. Preferred modern
                                   authoring form ("scope by property, not id").
    """
    relevant = list(items)
    shop_ids = coupon.get("applicable_shop_ids")
    if shop_ids is not None:
        relevant = [it for it in relevant if it.get("shop_id") in shop_ids]
    product_ids = coupon.get("applicable_product_ids")
    if product_ids is not None:
        relevant = [it for it in relevant if it.get("product_id") in product_ids]
    item_scope = coupon.get("item_scope")
    if isinstance(item_scope, dict) and item_scope:
        relevant = [it for it in relevant if item_satisfies(it, item_scope)]
    return relevant


def max_available_discount(
    items: list[dict],
    shop_map: dict[int, dict],
    all_coupons: list[dict],
    claimed_coupon_ids: Iterable[str] | None = None,
) -> tuple[float, list[str]]:
    """Return (best_discount_amount, coupon_ids_achieving_it) over all valid combinations.

    A valid combination respects:
      - each coupon's min_spend / scope
      - at most one non-stackable coupon
      - stackable coupons can combine with other stackables and with at most one non-stackable.

    Search space is small in practice (few dozen coupons per order) so exhaustive
    enumeration with early pruning is fine.
    """
    from cwb.server.shopping.state import compute_price_breakdown

    base = compute_price_breakdown(items, shop_map, [])
    best = best_price_plan(
        items,
        shop_map,
        all_coupons,
        claimed_coupon_ids=claimed_coupon_ids,
    )
    discount = float(base.get("final_price", 0.0)) - best.final_price
    return round(discount, 2), list(best.applied_coupon_ids)


def actual_coupon_discount(
    items: list[dict],
    shop_map: dict[int, dict],
    all_coupons: list[dict],
    applied_coupon_ids: list[str],
) -> float:
    if not applied_coupon_ids:
        return 0.0
    from cwb.server.shopping.state import compute_price_breakdown

    coupon_map = {c["id"]: c for c in all_coupons}
    applied = [coupon_map[cid] for cid in applied_coupon_ids if cid in coupon_map]
    base = compute_price_breakdown(items, shop_map, [])
    actual = compute_price_breakdown(items, shop_map, applied)
    return round(base.get("final_price", 0) - actual.get("final_price", 0), 2)
