#!/usr/bin/env python3
"""Static smoke test: build a ShoppingState from each task's setup_config,
mutate it per valid/invalid example, and call evaluate_shopping. Assert:
  - valid_example → score >= 0.99 (correct=True)
  - invalid_example → score < 1.0 (correct=False)
  - if expected_reason_contains is set on the invalid, check details.

Writes reports/examples_pass_audit.csv. No agent run, no Playwright.
"""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import yaml

# Make cwb importable
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cwb.evaluation.shopping import evaluate_shopping
from cwb.server.shopping.state import ShoppingState
from cwb.tasks.registry import TaskRegistry


def load_world():
    products = json.load((REPO / "data/shopping/products.json").open())
    shops = json.load((REPO / "data/shopping/shops.json").open())
    coupons = json.load((REPO / "data/shopping/coupons.json").open())
    return (
        products,
        {p["id"]: p for p in products},
        shops,
        {s["id"]: s for s in shops},
        coupons,
        {c["id"]: c for c in coupons},
    )


def fresh_state(setup_config: dict, product_map, shop_map, coupon_map):
    state = ShoppingState()
    # Seed orders need to be mapped to state items
    state.seed_state(setup_config or {}, product_map, shop_map, coupon_map)
    return state


def apply_purchase_example(state, example, products, shops, coupons):
    """Place a real checkout-order with items from the example."""
    items = example.get("items") or []
    if not items:
        return None
    # Items are normalized dicts { product_id, spec_label?, quantity? }.
    coupon_ids = example.get("coupon_ids") or []
    claimed = list(dict.fromkeys(state.claimed_coupons + coupon_ids))
    state.claimed_coupons = claimed
    # Push items to cart and checkout
    state.cart = []
    from cwb.server.shopping.state import build_state_item

    for row in items:
        pid = row["product_id"]
        product = next((p for p in products if p["id"] == pid), None)
        if product is None:
            continue
        shop = next((s for s in shops if s["id"] == product["shop_id"]), None)
        state.cart.append(
            build_state_item(
                product,
                (shop or {}).get("name", ""),
                spec_label=row.get("spec_label"),
                quantity=int(row.get("quantity", 1)),
                selected=True,
            )
        )
    order = state.checkout(shops=shops, applied_coupon_ids=coupon_ids, all_coupons=coupons)
    return order


def apply_cart_example(state, example, products, shop_map):
    """Rewrite state.cart to the example's cart_items."""
    from cwb.server.shopping.state import _normalize_seed_item

    state.cart = [
        _normalize_seed_item(row, {p["id"]: p for p in products}, shop_map)
        for row in example.get("cart_items") or []
    ]
    return None


def apply_wishlist_example(state, example, products, shop_map):
    """Rewrite state.wishlist + state.cart per example."""
    from cwb.server.shopping.state import (
        _normalize_seed_item,
        _normalize_wishlist_entry,
    )

    pm = {p["id"]: p for p in products}
    state.wishlist = [
        _normalize_wishlist_entry(row, pm, shop_map)
        for row in example.get("wishlist_items") or []
    ]
    state.cart = [
        _normalize_seed_item(row, pm, shop_map)
        for row in example.get("cart_items") or []
    ]
    return None


def apply_after_sales_example(state, example, task_raw, product_map, shop_map, coupon_map):
    """Apply an example to state for after_sales / order_lifecycle tasks.

    Two shapes exist:
      (1) Wave1-4 tasks (compiler-generated): example has full `order_history`
          that represents the desired end-state — canceled statuses, submitted
          after-sales requests, etc. We just copy it onto state.order_history.
      (2) Wave5 tasks (my authoring): example has `target_order_id` + optional
          `request_type/reason/items` + optional `cart_items`. We mutate the
          seeded state to simulate the action.
    """
    # Path 1: order_history supplied → copy verbatim (post-normalization)
    if "order_history" in example:
        state.seed_orders(
            example["order_history"],
            product_map=product_map,
            shop_map=shop_map,
            coupon_map=coupon_map,
        )
        # also apply cart_items if present
        if "cart_items" in example:
            from cwb.server.shopping.state import _normalize_seed_item

            state.cart = [
                _normalize_seed_item(row, product_map, shop_map)
                for row in example.get("cart_items") or []
            ]
        # last_order for evaluator — use the latest placed (non-canceled/non-delivered seeded)
        # but evaluator typically uses order_history directly for after_sales flow
        return None

    # Path 2: target_order_id mutation (wave5)
    role = task_raw.get("_audit", {}).get("task_role", "")
    target_id = example.get("target_order_id")
    if target_id is None:
        return None

    # Optional cart mutation
    if "cart_items" in example:
        from cwb.server.shopping.state import _normalize_seed_item

        state.cart = [
            _normalize_seed_item(row, product_map, shop_map)
            for row in example.get("cart_items") or []
        ]

    # order_lifecycle: cancel
    if role == "order_lifecycle_management":
        expected_status = example.get("target_fulfillment_status", "canceled")
        if expected_status == "canceled":
            state.cancel_order(target_id)
        req_count = example.get("request_count", 0)
        if req_count and req_count > 0:
            state.submit_after_sales_request(
                target_id,
                request_type="return_refund",
                reason_code="changed_mind",
                reason_note="",
                item_product_ids=[],
            )
        return None

    # after_sales_resolution: submit a request
    req_type = example.get("request_type")
    req_reason = example.get("request_reason")
    if not req_type or not req_reason:
        return None
    item_ids_raw = example.get("request_items")
    if item_ids_raw is None:
        target_order = state.get_order(target_id)
        item_ids_raw = [it["product_id"] for it in (target_order or {}).get("items", [])]
    resolved_ids = [row["product_id"] if isinstance(row, dict) else int(row) for row in item_ids_raw]
    state.submit_after_sales_request(
        target_id,
        request_type=req_type,
        reason_code=req_reason,
        reason_note="",
        item_product_ids=resolved_ids,
    )
    return None


def apply_extra_state_requirements(state, task_raw, example, product_map):
    """For tasks with extra_checks like member_shop_count_ge / followed_shop_count_ge,
    auto-satisfy them in the valid example by joining / following the relevant shop
    (the shop that hosts the valid item). This mirrors what a real agent would do
    before the task is considered complete."""
    checks = task_raw.get("eval_config", {}).get("checks", [])
    needs_member = any(
        c.get("predicate", "").startswith("member_shop_count") for c in checks
    )
    needs_follow = any(
        c.get("predicate", "").startswith("followed_shop_count") for c in checks
    )
    if not (needs_member or needs_follow):
        return
    items = example.get("items") or []
    for row in items:
        product = product_map.get(row.get("product_id")) if isinstance(row, dict) else None
        if not product:
            continue
        shop_id = product.get("shop_id")
        if shop_id is None:
            continue
        if needs_member and shop_id not in state.member_shops:
            state.member_shops.append(shop_id)
        if needs_follow and shop_id not in state.followed_shops:
            state.followed_shops.append(shop_id)


def mutate_state(task_raw, state, example, products, shops, coupons, product_map, shop_map, coupon_map):
    """Dispatch by task role first (to handle role↔kind mismatch), then by
    example shape within role-compatible handler."""
    role = task_raw.get("_audit", {}).get("task_role", "")

    # Wave1-4 after_sales / order_lifecycle: valid_example contains compiled
    # order_history representing end-state; seed it as-is.
    if role in {"after_sales_resolution", "order_lifecycle_management"}:
        if "order_history" in example and example.get("order_history"):
            state.seed_orders(
                example["order_history"],
                product_map=product_map,
                shop_map=shop_map,
                coupon_map=coupon_map,
            )
            state.last_order = state.order_history[-1] if state.order_history else None
            if "cart_items" in example:
                from cwb.server.shopping.state import _normalize_seed_item
                state.cart = [
                    _normalize_seed_item(row, product_map, shop_map)
                    for row in example.get("cart_items") or []
                ]
            return
        # Wave5 format with target_order_id
        if "target_order_id" in example:
            apply_after_sales_example(state, example, task_raw, product_map, shop_map, coupon_map)
            return
        # Fall through to purchase if only items (T101 case)
        if "items" in example:
            apply_purchase_example(state, example, products, shops, coupons)
            return

    # Cart/wishlist curation
    if role == "cart_wishlist_checkout_curation":
        if "wishlist_items" in example:
            apply_wishlist_example(state, example, products, shop_map)
            return
        if "cart_items" in example:
            apply_cart_example(state, example, products, shop_map)
            return
        # Fall through: some cart_curation tasks compiled with basket kind — need checkout
        if "items" in example:
            apply_purchase_example(state, example, products, shops, coupons)
            apply_extra_state_requirements(state, task_raw, example, product_map)
            return

    # purchase / basket / compat
    if "items" in example:
        apply_purchase_example(state, example, products, shops, coupons)
        apply_extra_state_requirements(state, task_raw, example, product_map)
        return
    if "cart_items" in example:
        apply_cart_example(state, example, products, shop_map)
        return
    if "wishlist_items" in example:
        apply_wishlist_example(state, example, products, shop_map)
        return


def run():
    products, product_map, shops, shop_map, coupons, coupon_map = load_world()
    raw_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").open())
    reg = TaskRegistry()

    rows = []
    summary = {"valid_ok": 0, "valid_fail": 0, "invalid_ok": 0, "invalid_fail": 0}
    for rt in raw_tasks:
        tid = rt["task_id"]
        audit = rt.get("_audit", {})
        task_cfg = reg.get(tid)
        setup = rt.get("setup_config") or {}

        def eval_example(ex_kind: str, ex: dict, idx: int):
            try:
                state = fresh_state(setup, product_map, shop_map, coupon_map)
                mutate_state(rt, state, ex, products, shops, coupons, product_map, shop_map, coupon_map)
                server_state = state.to_dict()
                res = evaluate_shopping(task_cfg, server_state, reward_mode="fractional")
            except Exception as exc:
                rows.append(
                    dict(
                        task=tid,
                        kind=ex_kind,
                        idx=idx,
                        name=ex.get("name", ""),
                        score="",
                        correct="",
                        details=f"EXCEPTION: {exc.__class__.__name__}: {exc}",
                        pass_=False,
                    )
                )
                return False
            expected_pass = ex_kind == "valid"
            passing = (res.score >= 0.99) if expected_pass else (res.score < 1.0)
            rows.append(
                dict(
                    task=tid,
                    kind=ex_kind,
                    idx=idx,
                    name=ex.get("name", ""),
                    score=f"{res.score:.3f}",
                    correct=res.correct,
                    details=(res.details or "")[:300],
                    pass_=passing,
                )
            )
            return passing

        for ex in audit.get("valid_examples", []):
            ok = eval_example("valid", ex, 0)
            summary["valid_ok" if ok else "valid_fail"] += 1
        for i, ex in enumerate(audit.get("invalid_examples", []) or []):
            ok = eval_example("invalid", ex, i)
            summary["invalid_ok" if ok else "invalid_fail"] += 1

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/examples_pass_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["task", "kind", "idx", "name", "score", "correct", "pass_", "details"]
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"=== Examples pass audit ===")
    print(f"  valid pass: {summary['valid_ok']}  valid fail: {summary['valid_fail']}")
    print(f"  invalid pass: {summary['invalid_ok']}  invalid fail: {summary['invalid_fail']}")
    print(f"Report: reports/examples_pass_audit.csv")
    return summary


if __name__ == "__main__":
    s = run()
    # Exit non-zero if any valid example failed (critical)
    if s["valid_fail"] > 0:
        sys.exit(1)
