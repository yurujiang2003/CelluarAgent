"""Shared helpers for task audit tests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from cwb.evaluation.shopping import evaluate_shopping
from cwb.server.shopping.state import compute_price_breakdown
from cwb.tasks.registry import TaskRegistry


ROOT_DIR = Path(__file__).resolve().parents[1]
TASKS_DIR = ROOT_DIR / "data" / "tasks"
TASKS_PATHS = sorted(TASKS_DIR.glob("shopping*_tasks.yaml"))
SHOPPING_DATA_DIR = ROOT_DIR / "data" / "shopping"

RAW_TASKS = []
for task_path in TASKS_PATHS:
    RAW_TASKS.extend(yaml.safe_load(task_path.read_text(encoding="utf-8")))
RAW_TASKS_BY_ID = {task["task_id"]: task for task in RAW_TASKS}
TASK_REGISTRY = TaskRegistry()

PRODUCTS = {
    product["id"]: product
    for product in json.loads((SHOPPING_DATA_DIR / "products.json").read_text(encoding="utf-8"))
}
SHOPS = {
    shop["id"]: shop
    for shop in json.loads((SHOPPING_DATA_DIR / "shops.json").read_text(encoding="utf-8"))
}
COUPONS = {
    coupon["id"]: coupon
    for coupon in json.loads((SHOPPING_DATA_DIR / "coupons.json").read_text(encoding="utf-8"))
}


def _shopping_data_dir(variant: str = "default") -> Path:
    if variant == "default":
        return SHOPPING_DATA_DIR
    return ROOT_DIR / "data" / f"shopping_{variant}"


def _load_variant_data(variant: str = "default") -> tuple[dict[int, dict], dict[int, dict], dict[str, dict]]:
    data_dir = _shopping_data_dir(variant)
    products = {
        product["id"]: product
        for product in json.loads((data_dir / "products.json").read_text(encoding="utf-8"))
    }
    shops = {
        shop["id"]: shop
        for shop in json.loads((data_dir / "shops.json").read_text(encoding="utf-8"))
    }
    coupons = {
        coupon["id"]: coupon
        for coupon in json.loads((data_dir / "coupons.json").read_text(encoding="utf-8"))
    }
    return products, shops, coupons


def canonicalize_check(check: dict) -> tuple[str, str, str]:
    """Return a comparable representation of a runtime spec/check entry.

    Accepts both canonical PropertySpec dicts and (legacy) field/operator
    dicts so the task-audit can compare specs across shapes without caring
    about authoring form.
    """
    if "logical" in check:
        return (
            "logical",
            check["logical"],
            json.dumps([canonicalize_check(c) for c in check.get("of") or []], sort_keys=True),
        )
    if "namespace" in check and "predicate" in check:
        return (
            check["namespace"],
            check["predicate"],
            json.dumps(check.get("params") or {}, sort_keys=True, default=str),
        )
    return (
        check["field"],
        check["operator"],
        json.dumps(check["value"], sort_keys=True),
    )


def build_item(
    item_spec: dict,
    products: dict[int, dict] | None = None,
    shops: dict[int, dict] | None = None,
) -> dict:
    """Build an order item from audit metadata."""
    products = PRODUCTS if products is None else products
    shops = SHOPS if shops is None else shops

    product = products[item_spec["product_id"]]
    shop = shops[product["shop_id"]]
    spec_label = item_spec.get("spec_label", product["specs"][0]["label"])
    spec = next(
        (entry for entry in product["specs"] if entry["label"] == spec_label),
        product["specs"][0],
    )

    item = {
        "product_id": product["id"],
        "name": product["name"],
        "category": product["category"],
        "spec_label": spec["label"],
        "spec_price": spec["price"],
        "price": spec["price"],
        "shop_id": product["shop_id"],
        "shop_name": shop["name"],
        "condition": product["condition"],
        "shipping_days": product.get("shipping_days"),
        "feature_tags": list(product.get("feature_tags", [])),
        "comparison_attributes": dict(product.get("comparison_attributes", {})),
        "compatibility_tags": list(product.get("compatibility_tags", [])),
        "delivery_methods": sorted(
            {
                option.get("method")
                for option in product.get("shipping_options", [])
                if option.get("method")
            }
        ),
        "quantity": item_spec.get("quantity", 1),
        "selected": item_spec.get("selected", True),
    }

    overrides = {
        key: value
        for key, value in item_spec.items()
        if key not in {"product_id", "spec_label", "quantity", "selected"}
    }
    item.update(overrides)
    return item


def build_wishlist_entry(
    entry_spec: dict,
    products: dict[int, dict] | None = None,
    shops: dict[int, dict] | None = None,
) -> dict:
    products = PRODUCTS if products is None else products
    shops = SHOPS if shops is None else shops

    product = products[entry_spec["product_id"]]
    shop = shops[product["shop_id"]]
    preferred_spec_label = entry_spec.get("preferred_spec_label")
    if preferred_spec_label is None:
        preferred_spec_label = entry_spec.get("spec_label", product["specs"][0]["label"])

    entry = {
        "product_id": product["id"],
        "product_name": product["name"],
        "shop_id": product["shop_id"],
        "shop_name": shop["name"],
        "preferred_spec_label": preferred_spec_label,
        "selected": entry_spec.get("selected", False),
    }
    overrides = {
        key: value
        for key, value in entry_spec.items()
        if key not in {"product_id", "preferred_spec_label", "spec_label", "selected"}
    }
    entry.update(overrides)
    return entry


def build_order(
    order_spec: dict,
    products: dict[int, dict],
    shops: dict[int, dict],
    coupons: dict[str, dict],
) -> dict:
    order = dict(order_spec)
    items = [
        build_item(item_spec, products=products, shops=shops)
        for item_spec in order_spec.get("items", [])
    ]
    order["items"] = items
    coupon_ids = order.get("applied_coupons", order.get("coupon_ids", []))
    applied_coupons = [coupons[coupon_id] for coupon_id in coupon_ids if coupon_id in coupons]
    if "breakdown" not in order or "final_price" not in order:
        breakdown = compute_price_breakdown(items, shops, applied_coupons)
        order["breakdown"] = breakdown
        order["final_price"] = breakdown["final_price"]
    order.setdefault("applied_coupons", coupon_ids)
    order.setdefault("checkout_mode", "cart")
    order.setdefault("after_sales_requests", [])
    return order


def build_server_state(example: dict, variant: str = "default") -> dict:
    """Construct a server-state payload from an audit example."""
    products, shops, coupons = _load_variant_data(variant)
    cart = [
        build_item(item_spec, products=products, shops=shops)
        for item_spec in example.get("cart_items", [])
    ]
    wishlist = [
        build_wishlist_entry(entry_spec, products=products, shops=shops)
        for entry_spec in example.get("wishlist_items", [])
    ]
    buy_now_items = [
        build_item(item_spec, products=products, shops=shops)
        for item_spec in example.get("buy_now_items", [])
    ]
    order_history = [
        build_order(order_spec, products=products, shops=shops, coupons=coupons)
        for order_spec in example.get("order_history", [])
    ]
    followed_shops = example.get("followed_shops", example.get("followed_shop_ids", []))
    member_shops = example.get("member_shops", example.get("member_shop_ids", []))
    claimed_coupons = example.get("claimed_coupon_ids", example.get("claimed_coupons", []))

    last_order = example.get("last_order")
    if last_order is not None:
        last_order = build_order(last_order, products=products, shops=shops, coupons=coupons)
    elif "items" in example:
        items = [build_item(item_spec, products=products, shops=shops) for item_spec in example["items"]]
        coupon_ids = example.get("coupon_ids", [])
        applied_coupons = [coupons[coupon_id] for coupon_id in coupon_ids if coupon_id in coupons]
        breakdown = compute_price_breakdown(items, shops, applied_coupons)
        last_order = {
            "items": items,
            "applied_coupons": coupon_ids,
            "followed_shops": followed_shops,
            "member_shops": member_shops,
            "breakdown": breakdown,
            "final_price": breakdown["final_price"],
            "checkout_mode": example.get("checkout_mode", "cart"),
            "after_sales_requests": example.get("after_sales_requests", []),
        }

    return {
        "cart": cart,
        "wishlist": wishlist,
        "buy_now_items": buy_now_items,
        "followed_shops": followed_shops,
        "member_shops": member_shops,
        "claimed_coupons": claimed_coupons,
        "order_history": order_history,
        "last_order": last_order,
    }


def evaluate_example(task_id: str, example: dict):
    """Evaluate one audit example against the task's runtime evaluator."""
    task = TASK_REGISTRY.get(task_id)
    return evaluate_shopping(task, build_server_state(example, variant=task.variant))
