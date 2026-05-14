"""Feasibility / density / optimality audits for shopping tasks.

The audit runs against the same evaluator contract used by benchmark tasks.
Candidate orders are synthesized from the live catalog, priced with the rule
engine's best available coupon set, and then checked with
``evaluate_shopping``. This keeps density measurements aligned with the
real benchmark rather than a parallel approximation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import yaml

from cwb.evaluation.shopping import evaluate_shopping
from cwb.evaluation import shopping_properties as props
from cwb.evaluation.shopping_spec import PropertySpec, iter_leaves, parse_check_list
from cwb.server.shopping.state import build_state_item
from cwb.tasks.schema import TaskConfig


ROOT_DIR = Path(__file__).resolve().parents[2]
TASKS_PATH = ROOT_DIR / "data" / "tasks" / "shopping_tasks.yaml"
SHOPPING_DIR = ROOT_DIR / "data" / "shopping"

PURCHASE_AUDIT_ROLES = {
    "constraint_grounded_purchase",
    "basket_and_voucher_optimization",
    "compatibility_and_substitute_purchase",
    "grounded_selection_purchase",
    "value_optimization_purchase",
    "compatibility_substitute_replenishment",
}

DENSITY_BANDS: dict[str, tuple[float, float]] = {
    "constraint_grounded_purchase": (0.02, 0.25),
    "compatibility_and_substitute_purchase": (0.02, 0.25),
    "basket_and_voucher_optimization": (0.003, 0.08),
    "grounded_selection_purchase": (0.02, 0.25),
    "compatibility_substitute_replenishment": (0.02, 0.25),
    "value_optimization_purchase": (0.003, 0.08),
}


@dataclass(frozen=True)
class DensityAudit:
    task_id: str
    role: str
    candidate_pool_size: int
    search_space_size: int
    feasible_count: int
    density: float
    band_status: str
    price_goal: str
    promo_goal: str
    optimal_solution_count: int | None
    objective_status: str


def load_raw_shopping_tasks() -> list[dict]:
    return yaml.safe_load(TASKS_PATH.read_text(encoding="utf-8"))


def raw_task_to_config(raw_task: dict) -> TaskConfig:
    clean = {key: value for key, value in raw_task.items() if not key.startswith("_")}
    return TaskConfig(**clean)


def _load_catalog(variant: str = "default") -> tuple[dict[int, dict], dict[int, dict], list[dict]]:
    if variant == "default":
        data_dir = SHOPPING_DIR
    else:
        data_dir = ROOT_DIR / "data" / f"shopping_{variant}"
    products = {
        row["id"]: row
        for row in json.loads((data_dir / "products.json").read_text(encoding="utf-8"))
    }
    shops = {
        row["id"]: row
        for row in json.loads((data_dir / "shops.json").read_text(encoding="utf-8"))
    }
    coupons = json.loads((data_dir / "coupons.json").read_text(encoding="utf-8"))
    return products, shops, coupons


def _description_categories(description: dict) -> set[str]:
    categories: set[str] = set()

    def _collect(desc: Any) -> None:
        if not isinstance(desc, dict):
            return
        category = desc.get("category")
        if isinstance(category, str):
            categories.add(category)
        category_any = desc.get("category_any")
        if isinstance(category_any, list):
            categories.update(str(cat) for cat in category_any)
        for key in (
            "all_items_match",
            "contains_product_matching",
            "not_contains_product_matching",
        ):
            _collect(desc.get(key))
        for child in desc.get("contains_products") or []:
            _collect(child)

    _collect(description)
    return categories


def _infer_candidate_categories(raw_task: dict, specs: list[Any]) -> set[str]:
    audit_categories = raw_task.get("_audit", {}).get("candidate_pool") or []
    if audit_categories:
        return {str(cat) for cat in audit_categories}

    categories: set[str] = set()
    for spec in specs:
        for leaf in iter_leaves(spec):
            if leaf.namespace != "order":
                continue
            if leaf.predicate == "category_all_equal":
                value = leaf.params.get("value")
                if value is not None:
                    categories.add(str(value))
            if leaf.predicate in {"order_contains_product_matching", "order_is_cheapest_satisfying"}:
                categories.update(_description_categories(leaf.params.get("description") or {}))

    if categories:
        return categories

    valid_example = raw_task.get("_audit", {}).get("valid_examples", [{}])[0]
    products, _shops, _coupons = _load_catalog(raw_task.get("variant", "default"))
    for item in valid_example.get("items", []):
        product = products.get(item.get("product_id"))
        if product is not None:
            categories.add(product.get("category"))
    return {category for category in categories if category}


def _combo_size(raw_task: dict, specs: list[Any]) -> int:
    for spec in specs:
        for leaf in iter_leaves(spec):
            if leaf.namespace == "order" and leaf.predicate == "items_count_eq":
                return int(leaf.params.get("value"))
    valid_example = raw_task.get("_audit", {}).get("valid_examples", [{}])[0]
    if valid_example.get("items"):
        return len(valid_example["items"])
    return 1


def _variant_pool(
    *,
    products: dict[int, dict],
    shops: dict[int, dict],
    categories: set[str],
) -> list[dict]:
    variants: list[dict] = []
    for product in products.values():
        if categories and product.get("category") not in categories:
            continue
        shop = shops.get(product.get("shop_id"))
        if shop is None:
            continue
        specs = product.get("specs") or [{}]
        for spec in specs:
            item = build_state_item(
                product,
                shop_name=shop.get("name", ""),
                spec_label=spec.get("label"),
            )
            item["_signature"] = (item.get("product_id"), item.get("spec_label"))
            variants.append(item)
    return variants


def _candidate_server_state(
    items: list[dict],
    *,
    shops: dict[int, dict],
    coupons: list[dict],
) -> dict:
    best = props.best_price_plan(items, shops, coupons)
    coupon_ids = list(best.applied_coupon_ids)
    breakdown = best.breakdown
    # Membership / follow are side-mechanics that the agent toggles at runtime
    # (sign up, follow). For feasibility we assume the agent has performed those
    # for every shop in the candidate basket, so tasks gated by ``member_shop_count_ge``
    # or ``followed_shop_count_ge`` can still pass when the product side is correct.
    item_shop_ids = sorted({int(it["shop_id"]) for it in items if it.get("shop_id") is not None})
    order = {
        "order_id": 1,
        "items": items,
        "applied_coupons": list(coupon_ids),
        "followed_shops": list(item_shop_ids),
        "member_shops": list(item_shop_ids),
        "breakdown": breakdown,
        "final_price": breakdown.get("final_price", 0.0),
        "checkout_mode": "cart",
        "after_sales_requests": [],
    }
    return {
        "cart": [],
        "wishlist": [],
        "buy_now_items": [],
        "followed_shops": list(item_shop_ids),
        "member_shops": list(item_shop_ids),
        "claimed_coupons": list(coupon_ids),
        "order_history": [order],
        "last_order": order,
    }


def _search_space_size(pool_size: int, combo_size: int) -> int:
    if combo_size <= 0 or pool_size < combo_size:
        return 0
    if combo_size == 1:
        return pool_size
    return sum(1 for _ in combinations(range(pool_size), combo_size))


def _band_status(role: str, density: float) -> str:
    low, high = DENSITY_BANDS[role]
    if density < low:
        return "tight"
    if density > high:
        return "loose"
    return "ok"


def audit_task_solution_density(raw_task: dict) -> DensityAudit:
    role = raw_task.get("_audit", {}).get("task_role")
    if role not in PURCHASE_AUDIT_ROLES:
        raise ValueError(f"Task {raw_task.get('task_id')} is not a purchase-density task: {role}")

    task = raw_task_to_config(raw_task)
    specs = parse_check_list(task.eval_config.get("checks", []), strict=True)
    products, shops, coupons = _load_catalog(task.variant)
    categories = _infer_candidate_categories(raw_task, specs)
    combo_size = _combo_size(raw_task, specs)
    variants = _variant_pool(
        products=products,
        shops=shops,
        categories=categories,
    )

    feasible_count = 0
    best_final: float | None = None
    optimal_solution_count = 0

    for combo in combinations(variants, combo_size):
        signatures = [item["_signature"] for item in combo]
        if len(signatures) != len(set(signatures)):
            continue
        order_items = [{key: value for key, value in item.items() if key != "_signature"} for item in combo]
        candidate_state = _candidate_server_state(order_items, shops=shops, coupons=coupons)
        result = evaluate_shopping(
            task,
            candidate_state,
            reward_mode="binary",
        )
        if not result.correct:
            continue
        feasible_count += 1
        final_price = float(candidate_state["last_order"]["final_price"])
        if best_final is None or final_price < best_final - 1e-6:
            best_final = final_price
            optimal_solution_count = 1
        elif best_final is not None and abs(final_price - best_final) <= 1e-6:
            optimal_solution_count += 1

    pool_size = len(variants)
    search_space = _search_space_size(pool_size, combo_size)
    density = feasible_count / search_space if search_space else 0.0
    price_goal = raw_task.get("_audit", {}).get("price_goal", "none")
    objective_status = "not_applicable"
    optimal_count: int | None = None
    if price_goal.startswith("min_final_price"):
        objective_status = "ok" if any(
            leaf.namespace == "order" and leaf.predicate == "order_is_cheapest_satisfying"
            for spec in specs
            for leaf in iter_leaves(spec)
        ) else "missing_optimality_check"
        optimal_count = optimal_solution_count

    return DensityAudit(
        task_id=task.task_id,
        role=role,
        candidate_pool_size=pool_size,
        search_space_size=search_space,
        feasible_count=feasible_count,
        density=round(density, 6),
        band_status=_band_status(role, density),
        price_goal=price_goal,
        promo_goal=raw_task.get("_audit", {}).get("promo_goal", "optional"),
        optimal_solution_count=optimal_count,
        objective_status=objective_status,
    )


__all__ = [
    "DensityAudit",
    "PURCHASE_AUDIT_ROLES",
    "audit_task_solution_density",
    "load_raw_shopping_tasks",
]
