"""L2 predicates: boolean properties over entities and entity sets.

Predicates are *pure* functions: they read an entity + a read-only
context and return bool. No rule / pricing side effects live here.

Every predicate is registered under a stable string name. Rules and
evaluators reference predicates by name, which makes them:

  * introspectable at runtime (rule engine can list all triggers)
  * replayable from YAML (Phase 2+ rule authoring)
  * overlap-auditable (Phase 4 evaluator contract)

Predicates are organised by entity family:

  * ``item.*``   — a single catalog product (SKU row)
  * ``shop.*``   — a single storefront row
  * ``cart.*``   — the entire server-side cart (or a selected subset)
  * ``order.*``  — a committed order
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping


PredicateFn = Callable[..., bool]


@dataclass(frozen=True)
class Predicate:
    name: str
    family: str  # item | shop | cart | order | generic
    fn: PredicateFn
    params: tuple[str, ...] = ()

    def __call__(self, *args: Any, **kwargs: Any) -> bool:
        return bool(self.fn(*args, **kwargs))


_REGISTRY: dict[str, Predicate] = {}


def register(name: str, family: str, *params: str) -> Callable[[PredicateFn], Predicate]:
    if not name or not family:
        raise ValueError("predicate name and family are required")

    def decorator(fn: PredicateFn) -> Predicate:
        if name in _REGISTRY:
            raise ValueError(f"predicate {name!r} already registered")
        pred = Predicate(name=name, family=family, fn=fn, params=tuple(params))
        _REGISTRY[name] = pred
        return pred

    return decorator


def lookup(name: str) -> Predicate:
    if name not in _REGISTRY:
        raise KeyError(f"unknown predicate: {name!r}")
    return _REGISTRY[name]


def all_predicates() -> dict[str, Predicate]:
    return dict(_REGISTRY)


# ---------------------------------------------------------------------------
# Context helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class World:
    """Read-only view of the shopping world handed to rule triggers."""

    product_map: Mapping[int, Mapping[str, Any]]
    shop_map: Mapping[int, Mapping[str, Any]]
    coupon_map: Mapping[str, Mapping[str, Any]]


def _price_of(item: Mapping[str, Any]) -> float:
    return float(item.get("spec_price", item.get("price", 0.0)))


def _qty_of(item: Mapping[str, Any]) -> int:
    return int(item.get("quantity", 1) or 1)


def _subtotal(items: Iterable[Mapping[str, Any]]) -> float:
    return round(sum(_price_of(i) * _qty_of(i) for i in items), 2)


# ---------------------------------------------------------------------------
# Item predicates
# ---------------------------------------------------------------------------


@register("item.has_feature_tag", "item", "tag")
def item_has_feature_tag(item: Mapping[str, Any], *, tag: str) -> bool:
    return tag in (item.get("feature_tags") or [])


@register("item.has_any_feature_tag", "item", "tags")
def item_has_any_feature_tag(item: Mapping[str, Any], *, tags: Iterable[str]) -> bool:
    tags_set = set(tags)
    return any(t in tags_set for t in (item.get("feature_tags") or []))


@register("item.has_all_feature_tags", "item", "tags")
def item_has_all_feature_tags(item: Mapping[str, Any], *, tags: Iterable[str]) -> bool:
    itags = set(item.get("feature_tags") or [])
    return set(tags).issubset(itags)


@register("item.lacks_feature_tag", "item", "tag")
def item_lacks_feature_tag(item: Mapping[str, Any], *, tag: str) -> bool:
    return tag not in (item.get("feature_tags") or [])


@register("item.has_compatibility_tag", "item", "tag")
def item_has_compatibility_tag(item: Mapping[str, Any], *, tag: str) -> bool:
    return tag in (item.get("compatibility_tags") or [])


@register("item.category_is", "item", "category")
def item_category_is(item: Mapping[str, Any], *, category: str) -> bool:
    return item.get("category") == category


@register("item.category_in", "item", "categories")
def item_category_in(item: Mapping[str, Any], *, categories: Iterable[str]) -> bool:
    return item.get("category") in set(categories)


@register("item.condition_is", "item", "condition")
def item_condition_is(item: Mapping[str, Any], *, condition: str) -> bool:
    return (item.get("condition") or "new") == condition


@register("item.comparison_attr_eq", "item", "key", "value")
def item_comparison_attr_eq(item: Mapping[str, Any], *, key: str, value: Any) -> bool:
    attrs = item.get("comparison_attributes") or {}
    if key not in attrs:
        return False
    actual = attrs[key]
    if isinstance(value, (list, tuple, set)) and isinstance(actual, list):
        return set(value).issubset(set(actual))
    return actual == value


@register("item.comparison_attr_at_least", "item", "key", "threshold")
def item_comparison_attr_at_least(
    item: Mapping[str, Any], *, key: str, threshold: float
) -> bool:
    attrs = item.get("comparison_attributes") or {}
    if key not in attrs:
        return False
    value = attrs[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value >= threshold


@register("item.is_import_version", "item")
def item_is_import_version(item: Mapping[str, Any]) -> bool:
    tags = set(item.get("feature_tags") or [])
    return "import_version" in tags and "domestic_version" not in tags


@register("item.is_220v_ready", "item")
def item_is_220v_ready(item: Mapping[str, Any]) -> bool:
    tags = set(item.get("feature_tags") or [])
    if "220v_compatible" in tags or "domestic_version" in tags:
        return True
    return bool((item.get("comparison_attributes") or {}).get("voltage") == 220)


@register("item.is_preorder_listing", "item")
def item_is_preorder_listing(item: Mapping[str, Any]) -> bool:
    tags = set(item.get("feature_tags") or [])
    if "preorder" in tags:
        return True
    return int(item.get("presale_days") or 0) > 0


# ---------------------------------------------------------------------------
# Shop predicates
# ---------------------------------------------------------------------------


@register("shop.has_profile_tag", "shop", "tag")
def shop_has_profile_tag(shop: Mapping[str, Any], *, tag: str) -> bool:
    tags = shop.get("_profile_tags")
    if tags is None:
        tags = ((shop.get("profile") or {}).get("hard_tags")) or []
    return tag in tags


@register("shop.has_any_profile_tag", "shop", "tags")
def shop_has_any_profile_tag(shop: Mapping[str, Any], *, tags: Iterable[str]) -> bool:
    present = shop.get("_profile_tags")
    if present is None:
        present = ((shop.get("profile") or {}).get("hard_tags")) or []
    tag_set = set(tags)
    return any(t in tag_set for t in present)


@register("shop.has_manipulated_reviews", "shop")
def shop_has_manipulated_reviews(shop: Mapping[str, Any]) -> bool:
    return shop_has_any_profile_tag(
        shop, tags=("manipulated_positive_reviews", "manipulated_reviews_subtle")
    )


@register("shop.is_brand_authorized", "shop")
def shop_is_brand_authorized(shop: Mapping[str, Any]) -> bool:
    return shop_has_profile_tag(shop, tag="brand_authorized")


@register("shop.is_high_complaint_volume", "shop")
def shop_is_high_complaint_volume(shop: Mapping[str, Any]) -> bool:
    if shop_has_profile_tag(shop, tag="high_complaint_volume"):
        return True
    rate = shop.get("negative_review_rate")
    try:
        return rate is not None and float(rate) > 0.08
    except (TypeError, ValueError):
        return False


@register("shop.rating_at_least", "shop", "threshold")
def shop_rating_at_least(shop: Mapping[str, Any], *, threshold: float) -> bool:
    rating = shop.get("rating")
    try:
        return rating is not None and float(rating) >= threshold
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Cart / order predicates
# ---------------------------------------------------------------------------


@register("cart.subtotal_at_least", "cart", "amount")
def cart_subtotal_at_least(items: Iterable[Mapping[str, Any]], *, amount: float) -> bool:
    return _subtotal(items) >= float(amount)


@register("cart.contains_product", "cart", "product_id")
def cart_contains_product(items: Iterable[Mapping[str, Any]], *, product_id: int) -> bool:
    return any(int(i.get("product_id", -1)) == int(product_id) for i in items)


@register("cart.contains_any_product", "cart", "product_ids")
def cart_contains_any_product(
    items: Iterable[Mapping[str, Any]], *, product_ids: Iterable[int]
) -> bool:
    ids = {int(p) for p in product_ids}
    return any(int(i.get("product_id", -1)) in ids for i in items)


@register("cart.contains_shop", "cart", "shop_id")
def cart_contains_shop(items: Iterable[Mapping[str, Any]], *, shop_id: int) -> bool:
    return any(int(i.get("shop_id", -1)) == int(shop_id) for i in items)


@register("cart.distinct_shop_count_at_least", "cart", "n")
def cart_distinct_shop_count_at_least(
    items: Iterable[Mapping[str, Any]], *, n: int
) -> bool:
    return len({int(i.get("shop_id", -1)) for i in items}) >= int(n)


@register("cart.all_items_match", "cart", "predicate_name", "predicate_args")
def cart_all_items_match(
    items: Iterable[Mapping[str, Any]],
    *,
    predicate_name: str,
    predicate_args: Mapping[str, Any] | None = None,
) -> bool:
    predicate = lookup(predicate_name)
    if predicate.family != "item":
        raise TypeError(
            f"cart.all_items_match requires an item predicate, got {predicate.family!r}"
        )
    kwargs = dict(predicate_args or {})
    return all(predicate(i, **kwargs) for i in items)


@register("cart.any_item_matches", "cart", "predicate_name", "predicate_args")
def cart_any_item_matches(
    items: Iterable[Mapping[str, Any]],
    *,
    predicate_name: str,
    predicate_args: Mapping[str, Any] | None = None,
) -> bool:
    predicate = lookup(predicate_name)
    if predicate.family != "item":
        raise TypeError(
            f"cart.any_item_matches requires an item predicate, got {predicate.family!r}"
        )
    kwargs = dict(predicate_args or {})
    return any(predicate(i, **kwargs) for i in items)


__all__ = [
    "Predicate",
    "World",
    "register",
    "lookup",
    "all_predicates",
]
