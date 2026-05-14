"""Derived-state interfaces for the shopping server.

These helpers expose high-level questions about the current state that are
used by property-based evaluation. The actual predicate logic lives in
``cwb.evaluation.shopping_properties`` to avoid an import cycle; this module
is a thin convenience facade that loads catalog data and plugs it in.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from cwb.evaluation import shopping_properties as props


def _data_dir(variant: str = "default") -> Path:
    base = Path(__file__).resolve().parents[3] / "data"
    return base / ("shopping" if variant == "default" else f"shopping_{variant}")


@lru_cache(maxsize=None)
def _load_products(variant: str) -> dict[int, dict]:
    with (_data_dir(variant) / "products.json").open("r", encoding="utf-8") as fh:
        return {p["id"]: p for p in json.load(fh)}


@lru_cache(maxsize=None)
def _load_shops(variant: str) -> dict[int, dict]:
    with (_data_dir(variant) / "shops.json").open("r", encoding="utf-8") as fh:
        return {s["id"]: s for s in json.load(fh)}


@lru_cache(maxsize=None)
def _load_coupons(variant: str) -> list[dict]:
    with (_data_dir(variant) / "coupons.json").open("r", encoding="utf-8") as fh:
        return json.load(fh)


def product_satisfies(
    product_id: int,
    description: dict,
    variant: str = "default",
) -> bool:
    """True iff the given product SKU satisfies every property in ``description``."""
    products = _load_products(variant)
    product = products.get(product_id)
    if product is None:
        return False
    shops = _load_shops(variant)
    shop = shops.get(product.get("shop_id"), {})
    item = {
        "product_id": product_id,
        "name": product.get("name", ""),
        "category": product.get("category", ""),
        "condition": product.get("condition", "new"),
        "feature_tags": list(product.get("feature_tags", [])),
        "delivery_methods": sorted({
            opt.get("method")
            for opt in product.get("shipping_options", [])
            if opt.get("method")
        }),
        "comparison_attributes": dict(product.get("comparison_attributes", {})),
        "compatibility_tags": list(product.get("compatibility_tags", [])),
        "shipping_days": product.get("shipping_days"),
        "spec_price": (product.get("specs") or [{}])[0].get("price", product.get("base_price")),
        "quantity": 1,
        "selected": True,
        "shop_id": product.get("shop_id"),
        "_shop": shop,
    }
    return props.item_satisfies(item, description)


def available_coupons_for(
    items: list[dict],
    claimed_coupon_ids: Iterable[str] | None = None,
    variant: str = "default",
) -> list[dict]:
    coupons = _load_coupons(variant)
    return props.applicable_coupons(items, coupons, claimed_coupon_ids=claimed_coupon_ids)


def max_available_discount(
    items: list[dict],
    claimed_coupon_ids: Iterable[str] | None = None,
    variant: str = "default",
) -> tuple[float, list[str]]:
    coupons = _load_coupons(variant)
    shops = _load_shops(variant)
    return props.max_available_discount(items, shops, coupons, claimed_coupon_ids=claimed_coupon_ids)


def find_orders_by_property(
    order_history: list[dict],
    description: dict,
    variant: str = "default",
) -> list[dict]:
    shops = _load_shops(variant)
    enriched = [dict(o, _shop_map=shops) for o in order_history]
    return props.filter_orders_by_description(enriched, description)
