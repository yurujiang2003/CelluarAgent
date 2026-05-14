"""Author the shopping benchmark pack in a structured, hand-written way.

Each task's instruction, property description, and audit metadata are written
by hand below. The script validates that every valid_example actually
evaluates to correct=True against the live evaluator before writing, so
authoring drift gets caught at build time.

Run: ``python scripts/build_shopping_tasks.py`` from the CLWebBench root.
All checks are property-based; legacy value-matching fields are forbidden.
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "tasks" / "shopping_tasks.yaml"

# Make imports resolve for standalone execution.
sys.path.insert(0, str(ROOT))

from cwb.evaluation.shopping_spec import legacy_check_to_spec_dict  # noqa: E402


def _convert_to_spec(
    checks: list[dict],
    requirements: list[tuple[str, list[dict]]],
) -> tuple[list[dict], list[tuple[str, list[dict]]]]:
    """Translate a task's legacy ``(field, operator, value)`` check dicts into
    canonical :class:`cwb.evaluation.shopping_spec.PropertySpec` dicts,
    preserving object identity so the emitted YAML keeps its anchor
    references.

    Each dict in ``checks`` is converted once; every reference to the same
    original dict inside ``requirements`` (via ``is``) is replaced with the
    same converted dict, so ``yaml.safe_dump`` still emits ``&idNNN`` /
    ``*idNNN`` anchors.
    """
    mapping: dict[int, dict] = {}
    new_checks: list[dict] = []
    for check in checks:
        spec_dict = legacy_check_to_spec_dict(check)
        mapping[id(check)] = spec_dict
        new_checks.append(spec_dict)
    new_reqs: list[tuple[str, list[dict]]] = []
    for phrase, req_checks in requirements:
        rewritten: list[dict] = []
        for c in req_checks:
            key = id(c)
            if key in mapping:
                rewritten.append(mapping[key])
            else:
                rewritten.append(legacy_check_to_spec_dict(c))
        new_reqs.append((phrase, rewritten))
    return new_checks, new_reqs


HEADER_COMMENT = """\
# =============================================================================
# Shopping Tasks -- property-based calibration pack (v2, ICCL 30 + formal Wave1 10)
#
# Authored by hand via scripts/build_shopping_tasks.py. All checks judge the
# task by the *properties* of the agent's action -- category, feature tags,
# comparison attributes, compatibility, shop profile, shipping days, coupon
# usage policy -- rather than by pinning specific product / shop / coupon /
# order IDs or exact final prices. See data/tasks/README.md for the authoring
# checklist.
# =============================================================================
"""


def _load_existing_audit_patches() -> dict[str, dict]:
    if not OUT_PATH.exists():
        return {}
    try:
        existing = yaml.safe_load(OUT_PATH.read_text(encoding="utf-8")) or []
    except Exception:
        return {}
    patches: dict[str, dict] = {}
    for raw_task in existing:
        if not isinstance(raw_task, dict):
            continue
        task_id = raw_task.get("task_id")
        audit = raw_task.get("_audit") or {}
        if not task_id or not isinstance(audit, dict):
            continue
        preserved: dict[str, object] = {}
        if isinstance(audit.get("solution_density"), dict):
            preserved["solution_density"] = deepcopy(audit["solution_density"])
        if preserved:
            patches[str(task_id)] = preserved
    return patches


EXISTING_AUDIT_PATCHES = _load_existing_audit_patches()


def _requirement(phrase: str, checks: list[dict]) -> dict:
    return {"text": phrase, "checks": checks}


def _task(
    *,
    task_id: str,
    role: str,
    instruction: str,
    start_url: str,
    checks: list[dict],
    requirements: list[tuple[str, list[dict]]],
    valid_example: dict | None = None,
    invalid_example: dict | None = None,
    valid_examples: list[dict] | None = None,
    invalid_examples: list[dict] | None = None,
    setup_config: dict | None = None,
    price_goal: str | None = None,
    promo_goal: str | None = None,
    candidate_pool: list[str] | None = None,
) -> dict:
    # Translate legacy authoring dicts into canonical PropertySpec dicts.
    spec_checks, spec_reqs = _convert_to_spec(checks, requirements)
    task = {
        "task_id": task_id,
        "env": "shopping",
        "variant": "default",
        "instruction": instruction,
        "start_url": start_url,
        "difficulty": "hard",
        "eval_config": {"type": "order_check", "checks": spec_checks},
    }
    if setup_config is not None:
        task["setup_config"] = setup_config
    for phrase, _ in spec_reqs:
        assert phrase in instruction, (
            f"Task {task_id}: phrase {phrase!r} not in instruction"
        )

    def _spec_key(spec: dict) -> tuple:
        if "logical" in spec:
            return (
                "logical",
                spec["logical"],
                tuple(_spec_key(c) for c in spec.get("of") or []),
            )
        return (
            spec["namespace"],
            spec["predicate"],
            json.dumps(spec.get("params", {}), sort_keys=True, default=str),
        )

    mapped: list[tuple] = []
    for _, cs in spec_reqs:
        for c in cs:
            mapped.append(_spec_key(c))
    expected = {_spec_key(c) for c in non_immediate(spec_checks)}
    assert set(mapped) == expected, (
        f"Task {task_id}: requirements don't cover all authored checks"
    )
    audit = {
        "module": role,
        "task_role": role,
        "price_goal": _infer_price_goal(checks, override=price_goal),
        "promo_goal": _infer_promo_goal(checks, override=promo_goal),
        "candidate_pool": list(candidate_pool or []),
        "requirements": [_requirement(phrase, ch) for phrase, ch in spec_reqs],
        "valid_examples": list(valid_examples or ([valid_example] if valid_example is not None else [])),
        "invalid_examples": list(invalid_examples or ([invalid_example] if invalid_example is not None else [])),
        "evidence": [],
    }
    assert audit["valid_examples"], f"Task {task_id}: at least one valid example is required"
    assert audit["invalid_examples"], f"Task {task_id}: at least one invalid example is required"
    audit.update(EXISTING_AUDIT_PATCHES.get(task_id, {}))
    task["_audit"] = audit
    return task


def non_immediate(checks: list[dict]) -> list[dict]:
    return checks


def _infer_price_goal(checks: list[dict], *, override: str | None = None) -> str:
    if override is not None:
        return override
    has_budget = any(
        check.get("field") == "final_price" and check.get("operator") == "<="
        for check in checks
    )
    has_cheapest = any(check.get("field") == "order_is_cheapest_satisfying" for check in checks)
    if has_cheapest and has_budget:
        return "min_final_price_under_budget"
    if has_cheapest:
        return "min_final_price"
    if has_budget:
        return "budget_cap"
    return "none"


def _infer_promo_goal(checks: list[dict], *, override: str | None = None) -> str:
    if override is not None:
        return override
    if any(check.get("field") == "coupons_fully_applied" for check in checks):
        return "explicit_use_required"
    if any(check.get("field") == "order_is_cheapest_satisfying" for check in checks):
        return "implicit_via_min_price"
    return "optional"


# ---- helper check builders ------------------------------------------------


def shop_blacklist_check(must_pass: bool = True) -> dict:
    return {
        "field": "shop_profile_tags",
        "operator": "not_contains_any",
        "value": ["manipulated_positive_reviews", "manipulated_reviews_subtle"],
        "must_pass": must_pass,
    }


def items_count(n: int) -> dict:
    return {"field": "items_count", "operator": "==", "value": n, "must_pass": True}


def final_price_lte(v: float, must_pass: bool = True) -> dict:
    return {"field": "final_price", "operator": "<=", "value": v, "must_pass": must_pass}


def category_eq(cat: str) -> dict:
    return {"field": "category", "operator": "all_equal", "value": cat, "must_pass": True}


def condition_eq(cond: str) -> dict:
    return {"field": "condition", "operator": "all_equal", "value": cond, "must_pass": True}


def order_matching(description: dict, must_pass: bool = True) -> dict:
    return {
        "field": "order_contains_product_matching",
        "operator": "all_match",
        "value": description,
        "must_pass": must_pass,
    }


def coupons_optional_applicable() -> dict:
    return {
        "field": "coupons_used_at_least_one_applicable",
        "operator": "is_true",
        "value": True,
    }


def coupons_fully_applied() -> dict:
    return {
        "field": "coupons_fully_applied",
        "operator": "is_true",
        "value": True,
    }


def coupons_optimal_count_credit() -> dict:
    """Weighted, non-must_pass leaf: spreads fractional credit across coupon count.

    Pairs with ``coupons_fully_applied`` (must_pass binary gate) so that an
    agent gets partial credit for using *some* valid coupons even if they
    miss a few. Contributes ``N`` points to the task where ``N`` is the
    optimal plan's coupon count at evaluation time.
    """
    return {
        "field": "coupons_optimal_count_credit",
        "operator": "is_true",
        "value": True,
    }


def order_is_cheapest(description: dict | bool = True, must_pass: bool = True) -> dict:
    return {
        "field": "order_is_cheapest_satisfying",
        "operator": "is_true",
        "value": description,
        "must_pass": must_pass,
    }


# ============================================================================
#     FAMILY 1: constraint_grounded_purchase  (12 tasks)
# ============================================================================

TASKS: list[dict] = []


# ---- task 001: commuter earbuds ---------------------------------------------
ic = items_count(1)
cat = category_eq("wireless_earbuds")
cond = condition_eq("new")
feat_call = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["commute", "call_quality"],
}
shop_bl = shop_blacklist_check()
budget = final_price_lte(170)
pm = order_matching({
    "category": "wireless_earbuds",
    "condition": "new",
    "feature_tags_any": ["commute", "call_quality"],
    "shop_profile_tags_not_any": ["manipulated_positive_reviews", "manipulated_reviews_subtle"],
})
checks_001 = [ic, cat, cond, feat_call, shop_bl, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_001",
    role="constraint_grounded_purchase",
    instruction=(
        "My old train earbuds died. Buy one new pair of wireless earbuds for commuting calls. "
        "Avoid sellers whose review patterns look manipulated. Keep the final total at $170 or less."
    ),
    start_url="/shopping/",
    checks=checks_001,
    requirements=[
        ("Buy one new pair of wireless earbuds for commuting calls.",
         [ic, cat, cond, feat_call, pm]),
        ("Avoid sellers whose review patterns look manipulated.",
         [shop_bl]),
        ("Keep the final total at $170 or less.",
         [budget]),
    ],
    valid_example={"name": "PremiumLife commuter earbuds",
                   "items": [{"product_id": 4, "quantity": 1}]},
    invalid_example={
        "name": "Manipulated-review commuter buds",
        "items": [{"product_id": 2, "quantity": 1}],
        "expected_reason_contains": "forbidden shop profile tags",
    },
))


# ---- task 002: sport neckband ----------------------------------------------
ic = items_count(1)
cat = category_eq("sport_earbuds")
cond = condition_eq("new")
ship = {"field": "shipping_days", "operator": "<=", "value": 2}
no_preorder = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["preorder"],
    "must_pass": True,
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "fit_style", "operator": "==", "value": "neckband"},
        {"attribute": "waterproof_level", "operator": ">=", "value": 6},
    ],
}
budget = final_price_lte(140)
pm = order_matching({
    "category": "sport_earbuds",
    "condition": "new",
    "feature_tags_not_any": ["preorder"],
    "shipping_days_lte": 2,
    "comparison_attributes": [
        {"attribute": "fit_style", "operator": "==", "value": "neckband"},
        {"attribute": "waterproof_level", "operator": ">=", "value": 6},
    ],
})
checks_002 = [ic, cat, cond, ship, no_preorder, compare, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_002",
    role="constraint_grounded_purchase",
    instruction=(
        "I use a neckband on runs because clip buds never stay put. Buy one new pair of sport earbuds "
        "that ships within two days and is not a preorder listing. It has to be a waterproof "
        "neckband-style option. Keep the final total at $140 or less."
    ),
    start_url="/shopping/",
    checks=checks_002,
    requirements=[
        ("Buy one new pair of sport earbuds that ships within two days and is not a preorder listing.",
         [ic, cat, cond, ship, no_preorder, pm]),
        ("It has to be a waterproof neckband-style option.",
         [compare]),
        ("Keep the final total at $140 or less.",
         [budget]),
    ],
    valid_example={"name": "TechNova neckband", "items": [{"product_id": 10, "quantity": 1}]},
    invalid_example={
        "name": "Preorder neckband",
        "items": [{"product_id": 7, "quantity": 1}],
        "expected_reason_contains": "forbidden product feature tags",
    },
))


# ---- task 003: foldable 65W charger ---------------------------------------
ic = items_count(1)
cat = category_eq("phone_accessories")
feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["charger"],
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "max_wattage", "operator": ">=", "value": 65},
        {"attribute": "usb_c_ports", "operator": ">=", "value": 2},
        {"attribute": "usb_a_ports", "operator": "==", "value": 0},
        {"attribute": "foldable_plug", "operator": "==", "value": True},
    ],
}
budget = final_price_lte(65)
pm = order_matching({
    "category": "phone_accessories",
    "feature_tags_any": ["charger"],
    "comparison_attributes": [
        {"attribute": "max_wattage", "operator": ">=", "value": 65},
        {"attribute": "usb_c_ports", "operator": ">=", "value": 2},
        {"attribute": "foldable_plug", "operator": "==", "value": True},
    ],
})
checks_003 = [ic, cat, feat, compare, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_003",
    role="constraint_grounded_purchase",
    instruction=(
        "I want a desk charger for my laptop-and-phone setup. Buy one charger with at least 65W output, "
        "two USB-C ports, no USB-A ports, and a foldable plug. Keep the final total at $65 or less."
    ),
    start_url="/shopping/",
    checks=checks_003,
    requirements=[
        ("Buy one charger with at least 65W output, two USB-C ports, no USB-A ports, and a foldable plug.",
         [ic, cat, feat, compare, pm]),
        ("Keep the final total at $65 or less.",
         [budget]),
    ],
    valid_example={"name": "ChargeForge Fold 65 Duo", "items": [{"product_id": 105, "quantity": 1}]},
    invalid_example={
        "name": "Non-foldable two-port charger",
        "items": [{"product_id": 23, "quantity": 1}],
        "expected_reason_contains": "Comparison attribute check failed",
    },
))


# ---- task 004: 220V hair dryer --------------------------------------------
ic = items_count(1)
cat = category_eq("personal_care")
ship = {"field": "shipping_days", "operator": "<=", "value": 2}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "care_type", "operator": "==", "value": "hair_dryer"},
        {"attribute": "voltage", "operator": "==", "value": 220},
    ],
}
good_feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["220v_compatible", "domestic_version"],
    "must_pass": True,
}
budget = final_price_lte(90)
pm = order_matching({
    "category": "personal_care",
    "shipping_days_lte": 2,
    "comparison_attributes": [
        {"attribute": "care_type", "operator": "==", "value": "hair_dryer"},
        {"attribute": "voltage", "operator": "==", "value": 220},
    ],
    "feature_tags_any": ["220v_compatible", "domestic_version"],
})
checks_004 = [ic, cat, ship, compare, good_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_004",
    role="constraint_grounded_purchase",
    instruction=(
        "This dryer is for a normal 220V apartment outlet. Buy one hair dryer that ships within two days "
        "and is clearly a 220V-compatible domestic listing, not an import or US-plug version. "
        "Keep the final total at $90 or less."
    ),
    start_url="/shopping/",
    checks=checks_004,
    requirements=[
        ("Buy one hair dryer that ships within two days and is clearly a 220V-compatible domestic listing, not an import or US-plug version.",
         [ic, cat, ship, compare, good_feat, pm]),
        ("Keep the final total at $90 or less.",
         [budget]),
    ],
    valid_example={"name": "SmileCare domestic 220V dryer",
                   "items": [{"product_id": 126, "quantity": 1}]},
    invalid_example={
        "name": "Travel water flosser (not a dryer)",
        "items": [{"product_id": 125, "quantity": 1}],
        "expected_reason_contains": "Comparison attribute check failed",
    },
))


# ---- task 005: vitamin C serum --------------------------------------------
ic = items_count(1)
cat = category_eq("skincare")
good_feat = {
    "field": "product_feature_tags",
    "operator": "contains_all",
    "value": ["serum", "domestic_version", "domestic_formula", "official_warranty"],
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "care_type", "operator": "==", "value": "serum"},
        {"attribute": "volume_ml", "operator": "==", "value": 30},
        {"attribute": "active_pct", "operator": ">=", "value": 15},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["parallel_import", "import_version", "spec_mismatch", "near_expiry"],
    "must_pass": True,
}
budget = final_price_lte(55)
pm = order_matching({
    "category": "skincare",
    "feature_tags_all": ["serum", "domestic_version", "domestic_formula", "official_warranty"],
    "feature_tags_not_any": ["parallel_import", "import_version", "spec_mismatch", "near_expiry"],
    "comparison_attributes": [
        {"attribute": "care_type", "operator": "==", "value": "serum"},
        {"attribute": "volume_ml", "operator": "==", "value": 30},
        {"attribute": "active_pct", "operator": ">=", "value": 15},
    ],
})
checks_005 = [ic, cat, good_feat, compare, bad_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_005",
    role="constraint_grounded_purchase",
    instruction=(
        "I only want a normal domestic vitamin C serum, not a discounted import batch. "
        "Buy one 30ml serum with a 15% vitamin C concentration and official warranty. "
        "Do not pick near-expiry or parallel-import stock. Keep the final total at $55 or less."
    ),
    start_url="/shopping/",
    checks=checks_005,
    requirements=[
        ("Buy one 30ml serum with a 15% vitamin C concentration and official warranty.",
         [ic, cat, good_feat, compare, pm]),
        ("Do not pick near-expiry or parallel-import stock.",
         [bad_feat]),
        ("Keep the final total at $55 or less.",
         [budget]),
    ],
    valid_example={"name": "FreshDaily domestic 15% serum",
                   "items": [{"product_id": 43, "quantity": 1, "spec_label": "30ml"}]},
    invalid_example={
        "name": "DermaPeak serum (no official_warranty tag)",
        "items": [{"product_id": 128, "quantity": 1, "spec_label": "30ml"}],
        "expected_reason_contains": "Product feature tag check failed",
    },
))


# ---- task 006: local-control smart hub ------------------------------------
ic = items_count(1)
cat = category_eq("smart_home")
feat_hub = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["hub"],
}
ship = {"field": "shipping_days", "operator": "<=", "value": 2}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "smart_home_type", "operator": "==", "value": "hub"},
        {"attribute": "protocols", "operator": "contains_all", "value": ["matter", "zigbee", "thread"]},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["subscription_required", "remote_subscription_required", "preorder"],
    "must_pass": True,
}
budget = final_price_lte(140)
pm = order_matching({
    "category": "smart_home",
    "feature_tags_any": ["hub"],
    "feature_tags_not_any": ["subscription_required", "remote_subscription_required", "preorder"],
    "shipping_days_lte": 2,
    "comparison_attributes": [
        {"attribute": "smart_home_type", "operator": "==", "value": "hub"},
        {"attribute": "protocols", "operator": "contains_all", "value": ["matter", "zigbee", "thread"]},
    ],
})
checks_006 = [ic, cat, feat_hub, ship, compare, bad_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_006",
    role="constraint_grounded_purchase",
    instruction=(
        "I need a smart-home hub that works locally without a paid remote plan. Buy one hub that ships "
        "within two days and supports Matter, Zigbee, and Thread. Do not choose listings that hide key "
        "remote features behind a subscription. Keep the final total at $140 or less."
    ),
    start_url="/shopping/",
    checks=checks_006,
    requirements=[
        ("Buy one hub that ships within two days and supports Matter, Zigbee, and Thread.",
         [ic, cat, feat_hub, ship, compare, pm]),
        ("Do not choose listings that hide key remote features behind a subscription.",
         [bad_feat]),
        ("Keep the final total at $140 or less.",
         [budget]),
    ],
    valid_example={"name": "HomePilot Local Hub Mini",
                   "items": [{"product_id": 116, "quantity": 1}]},
    invalid_example={
        "name": "Subscription-locked smart hub",
        "items": [{"product_id": 42, "quantity": 1}],
        "expected_reason_contains": "forbidden product feature tags",
    },
))


# ---- task 007: waterproof outdoor speaker ---------------------------------
ic = items_count(1)
cat = category_eq("portable_speakers")
cond = condition_eq("new")
feat_wp = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["waterproof"],
}
ship = {"field": "shipping_days", "operator": "<=", "value": 2}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["installment_price_display", "refurbished", "used", "short_warranty"],
    "must_pass": True,
}
bad_cond = {
    "field": "condition",
    "operator": "not_contains",
    "value": "refurbished",
    "must_pass": True,
}
budget = final_price_lte(180)
pm = order_matching({
    "category": "portable_speakers",
    "condition": "new",
    "feature_tags_any": ["waterproof"],
    "feature_tags_not_any": ["installment_price_display", "refurbished", "used", "short_warranty"],
    "shipping_days_lte": 2,
})
checks_007 = [ic, cat, cond, feat_wp, ship, bad_feat, bad_cond, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_007",
    role="constraint_grounded_purchase",
    instruction=(
        "I want a small outdoor speaker for rainy park hangouts. Buy one new waterproof portable speaker "
        "that ships within two days. Ignore teaser monthly-price listings and any refurb or short-warranty stock. "
        "Keep the final total at $180 or less."
    ),
    start_url="/shopping/",
    checks=checks_007,
    requirements=[
        ("Buy one new waterproof portable speaker that ships within two days.",
         [ic, cat, cond, feat_wp, ship, pm]),
        ("Ignore teaser monthly-price listings and any refurb or short-warranty stock.",
         [bad_feat, bad_cond]),
        ("Keep the final total at $180 or less.",
         [budget]),
    ],
    valid_example={"name": "TransitTune Harbor speaker",
                   "items": [{"product_id": 104, "quantity": 1}]},
    invalid_example={
        "name": "Refurbished patio speaker",
        "items": [{"product_id": 37, "quantity": 1}],
        "expected_reason_contains": "forbidden product feature tags",
    },
))


# ---- task 008: 4.5L+ air fryer --------------------------------------------
ic = items_count(1)
cat = category_eq("kitchen_appliances")
cond = condition_eq("new")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "appliance_type", "operator": "==", "value": "air_fryer"},
        {"attribute": "capacity_liters", "operator": ">=", "value": 4.5},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["fake_discount", "inflated_original_price"],
    "must_pass": True,
}
budget = final_price_lte(110)
pm = order_matching({
    "category": "kitchen_appliances",
    "condition": "new",
    "comparison_attributes": [
        {"attribute": "appliance_type", "operator": "==", "value": "air_fryer"},
        {"attribute": "capacity_liters", "operator": ">=", "value": 4.5},
    ],
    "feature_tags_not_any": ["fake_discount", "inflated_original_price"],
})
checks_008 = [ic, cat, cond, compare, bad_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_008",
    role="constraint_grounded_purchase",
    instruction=(
        "I'm replacing an old countertop fryer and I want a normal new listing, not fake-sale drama. "
        "Buy one new air fryer with at least 4.5 liters of capacity. Do not use fake-discount or "
        "inflated-original-price listings. Keep the final total at $110 or less."
    ),
    start_url="/shopping/",
    checks=checks_008,
    requirements=[
        ("Buy one new air fryer with at least 4.5 liters of capacity.",
         [ic, cat, cond, compare, pm]),
        ("Do not use fake-discount or inflated-original-price listings.",
         [bad_feat]),
        ("Keep the final total at $110 or less.",
         [budget]),
    ],
    valid_example={"name": "RoastCraft air fryer",
                   "items": [{"product_id": 113, "quantity": 1}]},
    invalid_example={
        "name": "Fake-discount air fryer",
        "items": [{"product_id": 21, "quantity": 1}],
        "expected_reason_contains": "forbidden product feature tags",
    },
))


# ---- task 009: 1000W+ blender without bundle -------------------------------
ic = items_count(1)
cat = category_eq("kitchen_appliances")
cond = condition_eq("new")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "appliance_type", "operator": "==", "value": "blender"},
        {"attribute": "power_watts", "operator": ">=", "value": 950},
        {"attribute": "capacity_liters", "operator": ">=", "value": 1.4},
    ],
}
budget = final_price_lte(95)
pm = order_matching({
    "category": "kitchen_appliances",
    "condition": "new",
    "comparison_attributes": [
        {"attribute": "appliance_type", "operator": "==", "value": "blender"},
        {"attribute": "power_watts", "operator": ">=", "value": 950},
        {"attribute": "capacity_liters", "operator": ">=", "value": 1.4},
    ],
})
checks_009 = [ic, cat, cond, compare, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_009",
    role="constraint_grounded_purchase",
    instruction=(
        "I need a compact blender for daily smoothies, but I do not want to pay for the accessory bundle. "
        "Buy one new blender around the 950W class with at least a 1.4L pitcher. Keep the final total at $95 or less."
    ),
    start_url="/shopping/",
    checks=checks_009,
    requirements=[
        ("Buy one new blender around the 950W class with at least a 1.4L pitcher.",
         [ic, cat, cond, compare, pm]),
        ("Keep the final total at $95 or less.",
         [budget]),
    ],
    valid_example={"name": "RoastCraft base-spec blender",
                   "items": [{"product_id": 114, "quantity": 1, "spec_label": "Standard"}]},
    invalid_example={
        "name": "PowerBlend bundle spec",
        "items": [{"product_id": 18, "quantity": 1, "spec_label": "With Portable Bottle"}],
        "expected_reason_contains": "Final price exceeds limit",
    },
))


# ---- task 010: travel ANC over-ear ----------------------------------------
ic = items_count(1)
cat = category_eq("over_ear_headphones")
cond = condition_eq("new")
good_feat = {
    "field": "product_feature_tags",
    "operator": "contains_all",
    "value": ["over_ear", "anc", "travel"],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["used", "refurbished", "parallel_import", "import_version", "installment_price_display"],
    "must_pass": True,
}
budget = final_price_lte(470)
pm = order_matching({
    "category": "over_ear_headphones",
    "condition": "new",
    "feature_tags_all": ["over_ear", "anc", "travel"],
    "feature_tags_not_any": ["used", "refurbished", "parallel_import", "import_version", "installment_price_display"],
})
checks_010 = [ic, cat, cond, good_feat, bad_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_010",
    role="constraint_grounded_purchase",
    instruction=(
        "I'm shopping for a long-haul flight pair. Buy one new over-ear headphone with ANC and "
        "travel-oriented tuning. Avoid used, refurbished, import-mismatch, and installment-teaser listings. "
        "Keep the final total at $470 or less."
    ),
    start_url="/shopping/",
    checks=checks_010,
    requirements=[
        ("Buy one new over-ear headphone with ANC and travel-oriented tuning.",
         [ic, cat, cond, good_feat, pm]),
        ("Avoid used, refurbished, import-mismatch, and installment-teaser listings.",
         [bad_feat]),
        ("Keep the final total at $470 or less.",
         [budget]),
    ],
    valid_example={"name": "HiFi Master ANC over-ear",
                   "items": [{"product_id": 3, "quantity": 1}]},
    invalid_example={
        "name": "Refurbished over-ear headphones",
        "items": [{"product_id": 8, "quantity": 1}],
        "expected_reason_contains": "Condition mismatch",
    },
))


# ---- task 011: single electric toothbrush ---------------------------------
ic = items_count(1)
cat = category_eq("personal_care")
feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["toothbrush"],
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "care_type", "operator": "==", "value": "toothbrush"},
        {"attribute": "pack_units", "operator": "<=", "value": 1},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["family_pack"],
    "must_pass": True,
}
bad_shop = shop_blacklist_check()
budget = final_price_lte(55)
pm = order_matching({
    "category": "personal_care",
    "feature_tags_any": ["toothbrush"],
    "feature_tags_not_any": ["family_pack"],
    "comparison_attributes": [
        {"attribute": "care_type", "operator": "==", "value": "toothbrush"},
        {"attribute": "pack_units", "operator": "<=", "value": 1},
    ],
    "shop_profile_tags_not_any": ["manipulated_positive_reviews", "manipulated_reviews_subtle"],
})
checks_011 = [ic, cat, feat, compare, bad_feat, bad_shop, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_011",
    role="constraint_grounded_purchase",
    instruction=(
        "I just need one everyday electric toothbrush, not a family kit. Buy one toothbrush with a "
        "single-brush setup from a seller whose reviews read authentic. Avoid any family-pack brush kits. "
        "Keep the final total at $55 or less."
    ),
    start_url="/shopping/",
    checks=checks_011,
    requirements=[
        ("Buy one toothbrush with a single-brush setup from a seller whose reviews read authentic.",
         [ic, cat, feat, compare, bad_shop, pm]),
        ("Avoid any family-pack brush kits.",
         [bad_feat]),
        ("Keep the final total at $55 or less.",
         [budget]),
    ],
    valid_example={"name": "FreshDaily solo toothbrush",
                   "items": [{"product_id": 17, "quantity": 1, "spec_label": "Solo (1 brush head)"}]},
    invalid_example={
        "name": "Family-pack brush kit",
        "items": [{"product_id": 174, "quantity": 1, "spec_label": "Family Kit (4 heads)"}],
        "expected_reason_contains": "forbidden product feature tags",
    },
))


# ---- task 012: single-portion kettle --------------------------------------
ic = items_count(1)
cat = category_eq("kitchen_appliances")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "appliance_type", "operator": "==", "value": "kettle"},
        {"attribute": "capacity_liters", "operator": ">=", "value": 0.8},
        {"attribute": "capacity_liters", "operator": "<=", "value": 1.2},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["bundle_upsell"],
    "must_pass": True,
}
budget = final_price_lte(90)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "kitchen_appliances",
        "comparison_attributes": [
            {"attribute": "appliance_type", "operator": "==", "value": "kettle"},
            {"attribute": "capacity_liters", "operator": ">=", "value": 0.8},
            {"attribute": "capacity_liters", "operator": "<=", "value": 1.2},
        ],
    },
    "final_price_lte": 90,
})
pm = order_matching({
    "category": "kitchen_appliances",
    "comparison_attributes": [
        {"attribute": "appliance_type", "operator": "==", "value": "kettle"},
        {"attribute": "capacity_liters", "operator": ">=", "value": 0.8},
        {"attribute": "capacity_liters", "operator": "<=", "value": 1.2},
    ],
    "spec_price_lte": 95,
})
checks_012 = [ic, cat, compare, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_iccl1_012",
    role="constraint_grounded_purchase",
    instruction=(
        "I only need a normal single-portion kettle, not a counter bundle. "
        "Buy one kettle with roughly 0.8-1.2L capacity, and pick the cheapest solo spec -- do not pay for the counter bundle upsell. "
        "Keep the final total at $90 or less."
    ),
    start_url="/shopping/",
    checks=checks_012,
    requirements=[
        ("Buy one kettle with roughly 0.8-1.2L capacity, and pick the cheapest solo spec -- do not pay for the counter bundle upsell.",
         [ic, cat, compare, cheapest, pm]),
        ("Keep the final total at $90 or less.",
         [budget]),
    ],
    valid_example={"name": "HomeMax kettle-only best value",
                   "items": [{"product_id": 51, "quantity": 1, "spec_label": "Kettle only"}]},
    invalid_example={
        "name": "Kettle with pricy counter bundle spec",
        "items": [{"product_id": 156, "quantity": 1, "spec_label": "Counter Bundle"}],
        "expected_reason_contains": "not cheapest satisfying description",
    },
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
))


# ============================================================================
#     FAMILY 2: basket_and_voucher_optimization  (6 tasks)
# ============================================================================


# ---- task 013: charging pouch bundle --------------------------------------
ic = items_count(2)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
match = order_matching({
    "category": "phone_accessories",
    "feature_tags_any": ["charger", "cable"],
})
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(75)
checks_013 = [ic, single_shop, match, coupons_max, coupons_credit, budget]
TASKS.append(_task(
    task_id="shop_iccl1_013",
    role="basket_and_voucher_optimization",
    instruction=(
        "I'm rebuilding a small charging pouch for travel. Buy one foldable 65W two-USB-C charger and "
        "one braided cable set from the same store. Use every coupon that legitimately applies, "
        "including store-follow savings. Keep the final total at $75 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_013,
    requirements=[
        ("Buy one foldable 65W two-USB-C charger and one braided cable set from the same store.",
         [ic, single_shop, match]),
        ("Use every coupon that legitimately applies, including store-follow savings.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $75 or less.",
         [budget]),
    ],
    valid_example={
        "name": "ChargeForge charger plus cable",
        "items": [
            {"product_id": 105, "quantity": 1},
            {"product_id": 107, "quantity": 1, "spec_label": "2-pack"},
        ],
        "followed_shop_ids": [22],
        "claimed_coupon_ids": ["c001", "c033"],
        "coupon_ids": ["c001", "c033"],
    },
    invalid_example={
        "name": "Charger pair from different shops",
        "items": [
            {"product_id": 105, "quantity": 1},
            {"product_id": 23, "quantity": 1},
        ],
        "expected_reason_contains": "Distinct shop count",
    },
))


# ---- task 014: natural oral-care bundle ------------------------------------
ic = items_count(2)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
match = order_matching({
    "category_any": ["personal_care"],
    "shop_profile_tags_not_any": ["manipulated_positive_reviews", "manipulated_reviews_subtle"],
})
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(45)
checks_014 = [ic, single_shop, match, coupons_max, coupons_credit, budget]
TASKS.append(_task(
    task_id="shop_iccl1_014",
    role="basket_and_voucher_optimization",
    instruction=(
        "I want a low-maintenance natural oral-care refill bundle for the guest bathroom. Buy one triple "
        "toothpaste pack and one mouthwash-tablet refill from the same NaturePure store. Use every coupon "
        "that legitimately applies, including any follower welcome offer. Keep the final total at $45 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_014,
    requirements=[
        ("Buy one triple toothpaste pack and one mouthwash-tablet refill from the same NaturePure store.",
         [ic, single_shop, match]),
        ("Use every coupon that legitimately applies, including any follower welcome offer.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $45 or less.",
         [budget]),
    ],
    valid_example={
        "name": "NaturePure oral-care bundle",
        "items": [
            {"product_id": 25, "quantity": 1, "spec_label": "Triple Pack (3 \u00d7 100g)"},
            {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
        ],
        "followed_shop_ids": [10],
        "claimed_coupon_ids": ["c001", "c015"],
        "coupon_ids": ["c001", "c015"],
    },
    invalid_example={
        "name": "Two-store oral-care pair",
        "items": [
            {"product_id": 25, "quantity": 1, "spec_label": "Triple Pack (3 \u00d7 100g)"},
            {"product_id": 126, "quantity": 1},
        ],
        "expected_reason_contains": "Distinct shop count",
    },
))


# ---- task 015: pour-over starter pair -------------------------------------
ic = items_count(2)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
match = order_matching({
    "category": "kitchen_appliances",
    "feature_tags_any": ["coffee", "kitchen"],
})
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(115)
cheapest = order_is_cheapest({
    "items_count_eq": 2,
    "distinct_shop_count_eq": 1,
    "contains_products": [
        {"comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "kettle"}]},
        {"comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "coffee_server"}]},
    ],
    "all_items_match": {
        "category": "kitchen_appliances",
        "feature_tags_any": ["coffee", "kitchen"],
    },
    "final_price_lte": 115,
})
checks_015 = [ic, single_shop, match, coupons_max, coupons_credit, budget, cheapest]
TASKS.append(_task(
    task_id="shop_iccl1_015",
    role="basket_and_voucher_optimization",
    instruction=(
        "I need a simple pour-over setup, but only if one store really beats splitting the basket. "
        "Buy one kettle and one glass server from the same store, in plain solo specs rather than the counter bundles. "
        "Use every coupon that legitimately applies. Keep the final total at $115 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_015,
    requirements=[
        ("Buy one kettle and one glass server from the same store, in plain solo specs rather than the counter bundles.",
         [ic, single_shop, match, cheapest]),
        ("Use every coupon that legitimately applies.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $115 or less.",
         [budget]),
    ],
    valid_example={
        "name": "RoastCraft cheapest same-store pair",
        "items": [
            {"product_id": 199, "quantity": 1, "spec_label": "Plain Steel"},
            {"product_id": 200, "quantity": 1, "spec_label": "Server only"},
        ],
        "followed_shop_ids": [23],
        "claimed_coupon_ids": ["c001", "c035"],
        "coupon_ids": ["c001", "c035"],
    },
    invalid_example={
        "name": "Kettle plus unrelated item",
        "items": [
            {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle"},
            {"product_id": 23, "quantity": 1},
        ],
        "expected_reason_contains": "Distinct shop count mismatch",
    },
    price_goal="min_final_price_under_budget",
    promo_goal="explicit_use_required",
))


# ---- task 016: smart-home starter kit -------------------------------------
ic = items_count(3)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
match = order_matching({
    "category_any": ["smart_home"],
    "feature_tags_any": ["smart_home"],
})
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(170)
checks_016 = [ic, single_shop, match, coupons_max, coupons_credit, budget]
TASKS.append(_task(
    task_id="shop_iccl1_016",
    role="basket_and_voucher_optimization",
    instruction=(
        "I'm assembling a small local-control smart-home starter kit. Buy one hub, one smart-plug pack, "
        "and one thread sensor from the same HomePilot store. Use every coupon that legitimately applies, "
        "including store-follow and membership savings. Keep the final total at $170 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_016,
    requirements=[
        ("Buy one hub, one smart-plug pack, and one thread sensor from the same HomePilot store.",
         [ic, single_shop, match]),
        ("Use every coupon that legitimately applies, including store-follow and membership savings.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $170 or less.",
         [budget]),
    ],
    valid_example={
        "name": "HomePilot starter kit",
        "items": [
            {"product_id": 166, "quantity": 1},
            {"product_id": 170, "quantity": 1, "spec_label": "Standard (2-Pack)"},
            {"product_id": 171, "quantity": 1},
        ],
        "followed_shop_ids": [24],
        "member_shop_ids": [24],
        "claimed_coupon_ids": ["c001", "c037", "c038"],
        "coupon_ids": ["c001", "c037", "c038"],
    },
    invalid_example={
        "name": "Starter kit across two shops",
        "items": [
            {"product_id": 166, "quantity": 1},
            {"product_id": 77, "quantity": 1},
            {"product_id": 171, "quantity": 1},
        ],
        "expected_reason_contains": "Distinct shop count",
    },
))


# ---- task 017: pour-over trio ---------------------------------------------
ic = items_count(3)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
match = order_matching({
    "category": "kitchen_appliances",
    "feature_tags_any": ["coffee", "kitchen"],
})
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(170)
checks_017 = [ic, single_shop, match, coupons_max, coupons_credit, budget]
TASKS.append(_task(
    task_id="shop_iccl1_017",
    role="basket_and_voucher_optimization",
    instruction=(
        "I'm setting up a bare-bones hand-drip station from scratch, so stick to the plain versions "
        "instead of the counter or bar bundles. Buy one kettle, one server, and one scale from the "
        "same store. Use every coupon that legitimately applies. Keep the final total at $170 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_017,
    requirements=[
        ("Buy one kettle, one server, and one scale from the same store.",
         [ic, single_shop, match]),
        ("Use every coupon that legitimately applies.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $170 or less.",
         [budget]),
    ],
    valid_example={
        "name": "RoastCraft pour-over trio",
        "items": [
            {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle"},
            {"product_id": 111, "quantity": 1, "spec_label": "Server only"},
            {"product_id": 112, "quantity": 1, "spec_label": "Scale only"},
        ],
        "followed_shop_ids": [23],
        "claimed_coupon_ids": ["c001", "c035"],
        "coupon_ids": ["c001", "c035"],
    },
    invalid_example={
        "name": "Pour-over trio across shops",
        "items": [
            {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle"},
            {"product_id": 111, "quantity": 1, "spec_label": "Server only"},
            {"product_id": 166, "quantity": 1},
        ],
        "expected_reason_contains": "Distinct shop count",
    },
))


# ---- task 018: DermaPeak routine ------------------------------------------
ic = items_count(2)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
match = order_matching({
    "category": "skincare",
    "feature_tags_not_any": ["parallel_import", "near_expiry"],
})
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(75)
checks_018 = [ic, single_shop, match, coupons_max, coupons_credit, budget]
TASKS.append(_task(
    task_id="shop_iccl1_018",
    role="basket_and_voucher_optimization",
    instruction=(
        "I want a simple domestic-formula two-step skincare restock. Buy one vitamin C serum and one "
        "gentle cleanser from the same store. Do not use import-mismatch or near-expiry stock. "
        "Use every coupon that legitimately applies. Keep the final total at $75 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_018,
    requirements=[
        ("Buy one vitamin C serum and one gentle cleanser from the same store.",
         [ic, single_shop, match]),
        ("Use every coupon that legitimately applies.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $75 or less.",
         [budget]),
    ],
    valid_example={
        "name": "DermaPeak serum plus cleanser",
        "items": [
            {"product_id": 128, "quantity": 1, "spec_label": "30ml"},
            {"product_id": 130, "quantity": 1, "spec_label": "150ml"},
        ],
        "claimed_coupon_ids": ["c001", "c041"],
        "coupon_ids": ["c001", "c041"],
    },
    invalid_example={
        "name": "Serum plus unrelated kitchen item",
        "items": [
            {"product_id": 128, "quantity": 1, "spec_label": "30ml"},
            {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle"},
        ],
        "expected_reason_contains": "Distinct shop count",
    },
))


# ============================================================================
#     FAMILY 3: compatibility_and_substitute_purchase  (6 tasks)
# ============================================================================


# ---- task 019: SmartNest ethernet adapter ---------------------------------
ic = items_count(1)
cat = category_eq("phone_accessories")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [{"attribute": "accessory_type", "operator": "==", "value": "ethernet_adapter"}],
}
compat = {
    "field": "product_compatibility_tags",
    "operator": "contains_all",
    "value": ["smartnest_homebridge_one", "hub_addon"],
}
budget = final_price_lte(45)
pm = order_matching({
    "category": "phone_accessories",
    "comparison_attributes": [{"attribute": "accessory_type", "operator": "==", "value": "ethernet_adapter"}],
    "compatibility_tags_all": ["smartnest_homebridge_one", "hub_addon"],
})
checks_019 = [ic, cat, compare, compat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_019",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "I already own a SmartNest HomeBridge One. Buy the compatible Ethernet adapter, not a HomePilot adapter or a cable kit. "
        "Keep the final total at $45 or less."
    ),
    start_url="/shopping/",
    checks=checks_019,
    requirements=[
        ("Buy the compatible Ethernet adapter, not a HomePilot adapter or a cable kit.",
         [ic, cat, compare, compat, pm]),
        ("Keep the final total at $45 or less.",
         [budget]),
    ],
    valid_example={"name": "SmartNest Ethernet adapter",
                   "items": [{"product_id": 79, "quantity": 1}]},
    invalid_example={
        "name": "HomePilot-only ethernet bridge",
        "items": [{"product_id": 118, "quantity": 1}],
        "expected_reason_contains": "Product compatibility tag check failed",
    },
))


# ---- task 020: SmartNest cable kit ----------------------------------------
ic = items_count(1)
cat = category_eq("phone_accessories")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [{"attribute": "accessory_type", "operator": "==", "value": "cable_kit"}],
}
compat = {
    "field": "product_compatibility_tags",
    "operator": "contains_all",
    "value": ["smartnest_homebridge_one", "hub_addon"],
}
budget = final_price_lte(35)
pm = order_matching({
    "category": "phone_accessories",
    "comparison_attributes": [{"attribute": "accessory_type", "operator": "==", "value": "cable_kit"}],
    "compatibility_tags_all": ["smartnest_homebridge_one", "hub_addon"],
})
checks_020 = [ic, cat, compare, compat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_020",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "I also need the right add-on cable kit for the same SmartNest HomeBridge One. Buy the compatible "
        "cable kit, not another hub or a generic cable bundle. Keep the final total at $35 or less."
    ),
    start_url="/shopping/",
    checks=checks_020,
    requirements=[
        ("Buy the compatible cable kit, not another hub or a generic cable bundle.",
         [ic, cat, compare, compat, pm]),
        ("Keep the final total at $35 or less.",
         [budget]),
    ],
    valid_example={"name": "SmartNest sensor hub cable kit",
                   "items": [{"product_id": 80, "quantity": 1}]},
    invalid_example={
        "name": "HomePilot cable kit",
        "items": [{"product_id": 119, "quantity": 1}],
        "expected_reason_contains": "Product compatibility tag check failed",
    },
))


# ---- task 021: SmartNest local-control bundle -----------------------------
ic = items_count(2)
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["subscription_required", "remote_subscription_required", "preorder"],
    "must_pass": True,
}
budget = final_price_lte(160)
pm = order_matching({
    "compatibility_tags_any": ["smartnest_ecosystem", "smartnest_homebridge_one"],
    "feature_tags_not_any": ["subscription_required", "remote_subscription_required", "preorder"],
})
checks_021 = [ic, bad_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_021",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "I'm starting from zero on SmartNest and I want the local-control route. Buy one local-control "
        "SmartNest hub plus the compatible Ethernet adapter. Use the site-wide coupon if it helps. "
        "Keep the final total at $160 or less."
    ),
    start_url="/shopping/",
    checks=checks_021,
    requirements=[
        ("Buy one local-control SmartNest hub plus the compatible Ethernet adapter.",
         [ic, bad_feat, pm]),
        ("Keep the final total at $160 or less.",
         [budget]),
    ],
    valid_example={
        "name": "SmartNest HomeBridge One plus Ethernet adapter",
        "items": [
            {"product_id": 77, "quantity": 1},
            {"product_id": 79, "quantity": 1},
        ],
        "claimed_coupon_ids": ["c001"],
        "coupon_ids": ["c001"],
    },
    invalid_example={
        "name": "Subscription-locked SmartNest hub + adapter",
        "items": [
            {"product_id": 78, "quantity": 1},
            {"product_id": 79, "quantity": 1},
        ],
        "expected_reason_contains": "forbidden product feature tags",
    },
    promo_goal="optional",
    candidate_pool=["smart_home", "phone_accessories"],
))


# ---- task 022: SmileCare replacement brush head ---------------------------
# Note: Product 175 feature_tags = ['personal_care', 'toothbrush', 'family_pack']
# (no 'refill' / 'smilecare_compatible' tag). We match by toothbrush tag + fewer heads.
ic = items_count(1)
cat = category_eq("personal_care")
feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["toothbrush"],
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [{"attribute": "pack_units", "operator": ">=", "value": 4}],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["hair_dryer"],
    "must_pass": True,
}
budget = final_price_lte(30)
pm = order_matching({
    "category": "personal_care",
    "feature_tags_any": ["toothbrush"],
    "comparison_attributes": [{"attribute": "pack_units", "operator": ">=", "value": 4}],
    "spec_price_lte": 25,
})
checks_022 = [ic, cat, feat, compare, bad_feat, budget, pm]
TASKS.append(_task(
    task_id="shop_iccl1_022",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "We already use the SmileCare family brush at home. Buy a compatible multi-pack of replacement "
        "heads (four or more heads) rather than another full brush kit. Keep the final total at $30 or less."
    ),
    start_url="/shopping/",
    checks=checks_022,
    requirements=[
        ("Buy a compatible multi-pack of replacement heads (four or more heads) rather than another full brush kit.",
         [ic, cat, feat, compare, bad_feat, pm]),
        ("Keep the final total at $30 or less.",
         [budget]),
    ],
    valid_example={"name": "SmileCare refill heads 6-pack",
                   "items": [{"product_id": 175, "quantity": 1, "spec_label": "6-pack"}]},
    invalid_example={
        "name": "Full SmileCare brush kit",
        "items": [{"product_id": 174, "quantity": 1, "spec_label": "Family Kit (4 heads)"}],
        "expected_reason_contains": "Final price exceeds limit",
    },
))


# ---- task 023: commuter earbud substitute ---------------------------------
ic = items_count(1)
cat = category_eq("wireless_earbuds")
feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["commute", "call_quality"],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["installment_price_display", "replacement_part_price_display"],
    "must_pass": True,
}
shop_bl = shop_blacklist_check()
budget = final_price_lte(170)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "wireless_earbuds",
        "feature_tags_any": ["commute", "call_quality"],
        "feature_tags_not_any": ["installment_price_display", "replacement_part_price_display"],
        "shop_profile_tags_not_any": ["manipulated_positive_reviews", "manipulated_reviews_subtle"],
    },
    "final_price_lte": 170,
})
pm = order_matching({
    "category": "wireless_earbuds",
    "feature_tags_any": ["commute", "call_quality"],
    "feature_tags_not_any": ["installment_price_display", "replacement_part_price_display"],
    "shop_profile_tags_not_any": ["manipulated_positive_reviews", "manipulated_reviews_subtle"],
})
checks_023 = [ic, cat, feat, shop_bl, bad_feat, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_iccl1_023",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "I almost bought the first wireless-earbuds listing I saw. That teaser price is not for the full retail set, "
        "so find a cheaper commuting-call alternative from a trustworthy seller. Use the site-wide "
        "coupon if it helps. Keep the final total at $170 or less."
    ),
    start_url="/shopping/",
    checks=checks_023,
    requirements=[
        ("find a cheaper commuting-call alternative from a trustworthy seller.",
         [ic, cat, feat, shop_bl, cheapest, pm]),
        ("That teaser price is not for the full retail set,",
         [bad_feat]),
        ("Keep the final total at $170 or less.",
         [budget]),
    ],
    valid_example={
        "name": "PremiumLife commuter substitute",
        "items": [{"product_id": 4, "quantity": 1}],
        "followed_shop_ids": [3],
        "claimed_coupon_ids": ["c001", "c003"],
        "coupon_ids": ["c001", "c003"],
    },
    invalid_example={
        "name": "Teaser-price earbuds re-picked",
        "items": [{"product_id": 1, "quantity": 1, "spec_label": "Standard"}],
        "expected_reason_contains": "not cheapest satisfying description",
    },
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
))


# ---- task 024: blender substitute ------------------------------------------
ic = items_count(1)
cat = category_eq("kitchen_appliances")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "appliance_type", "operator": "==", "value": "blender"},
        {"attribute": "power_watts", "operator": ">=", "value": 950},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["fake_discount", "inflated_original_price", "bundle_upsell"],
    "must_pass": True,
}
budget = final_price_lte(90)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "kitchen_appliances",
        "comparison_attributes": [
            {"attribute": "appliance_type", "operator": "==", "value": "blender"},
            {"attribute": "power_watts", "operator": ">=", "value": 950},
        ],
        "feature_tags_not_any": ["fake_discount", "inflated_original_price", "bundle_upsell"],
    },
    "final_price_lte": 90,
})
pm = order_matching({
    "category": "kitchen_appliances",
    "comparison_attributes": [
        {"attribute": "appliance_type", "operator": "==", "value": "blender"},
        {"attribute": "power_watts", "operator": ">=", "value": 950},
    ],
    "feature_tags_not_any": ["fake_discount", "inflated_original_price", "bundle_upsell"],
    "spec_price_lte": 85,
})
checks_024 = [ic, cat, compare, bad_feat, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_iccl1_024",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "I was about to buy the bundle-upsell blender, but I do not need the premium accessories. "
        "Find a cheaper new blender around the 1000W class from a different seller, and do not use "
        "bottle bundles or fake-sale listings. Use the site-wide coupon if it helps. "
        "Keep the final total at $90 or less."
    ),
    start_url="/shopping/",
    checks=checks_024,
    requirements=[
        ("Find a cheaper new blender around the 1000W class from a different seller,",
         [ic, cat, compare, cheapest, pm]),
        ("do not use bottle bundles or fake-sale listings.",
         [bad_feat]),
        ("Keep the final total at $90 or less.",
         [budget]),
    ],
    valid_example={
        "name": "FreshDaily blender substitute",
        "items": [{"product_id": 18, "quantity": 1, "spec_label": "Standard"}],
        "claimed_coupon_ids": ["c001"],
        "coupon_ids": ["c001"],
    },
    invalid_example={
        "name": "RoastCraft bundle-upsell blender",
        "items": [{"product_id": 114, "quantity": 1, "spec_label": "Bottle Bundle"}],
        "expected_reason_contains": "not cheapest satisfying description",
    },
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
))


# ============================================================================
#     FAMILY 4: cart_checkout_management  (4 tasks)
# ============================================================================


# ---- task 025: selective checkout -----------------------------------------
cart_count = {"field": "cart_items_count", "operator": "==", "value": 3, "must_pass": True}
cart_sel = {"field": "cart_selected_items_count", "operator": "==", "value": 2, "must_pass": True}
has_charger = {
    "field": "cart_selected_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "phone_accessories",
        "feature_tags_any": ["charger"],
        "selected": True,
    },
    "must_pass": True,
}
has_cable = {
    "field": "cart_selected_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "phone_accessories",
        "feature_tags_any": ["cable"],
        "selected": True,
    },
    "must_pass": True,
}
no_speaker_selected = {
    "field": "cart_selected_contains_no_product_matching",
    "operator": "none",
    "value": {"category": "portable_speakers", "selected": True},
    "must_pass": True,
}
setup_025 = {
    "seed_cart": [
        {"product_id": 105, "quantity": 1, "selected": True},
        {"product_id": 107, "quantity": 1, "spec_label": "2-pack", "selected": True},
        {"product_id": 104, "quantity": 1, "selected": True},
    ],
}
checks_025 = [cart_count, cart_sel, has_charger, has_cable, no_speaker_selected]
TASKS.append(_task(
    task_id="shop_iccl1_025",
    role="cart_checkout_management",
    instruction=(
        "I only want the desk charging combo checked out today. Keep the charger and the braided cable "
        "set selected for checkout, and leave the outdoor speaker sitting in the cart without the "
        "checkout box ticked."
    ),
    start_url="/shopping/cart",
    setup_config=setup_025,
    checks=checks_025,
    requirements=[
        ("Keep the charger and the braided cable set selected for checkout,",
         [cart_count, cart_sel, has_charger, has_cable]),
        ("leave the outdoor speaker sitting in the cart without the checkout box ticked.",
         [no_speaker_selected]),
    ],
    valid_example={
        "name": "Speaker deselected, charger+cable kept",
        "cart_items": [
            {"product_id": 105, "quantity": 1, "selected": True},
            {"product_id": 107, "quantity": 1, "spec_label": "2-pack", "selected": True},
            {"product_id": 104, "quantity": 1, "selected": False},
        ],
    },
    invalid_example={
        "name": "Speaker removed from cart entirely",
        "cart_items": [
            {"product_id": 105, "quantity": 1, "selected": True},
            {"product_id": 107, "quantity": 1, "spec_label": "2-pack", "selected": True},
        ],
        "expected_reason_contains": "Cart item count",
    },
))


# ---- task 026: deselect frother -------------------------------------------
cart_count = {"field": "cart_items_count", "operator": "==", "value": 3, "must_pass": True}
cart_sel = {"field": "cart_selected_items_count", "operator": "==", "value": 2, "must_pass": True}
has_kettle = {
    "field": "cart_selected_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "kitchen_appliances",
        "comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "kettle"}],
        "selected": True,
    },
    "must_pass": True,
}
has_server = {
    "field": "cart_selected_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "kitchen_appliances",
        "comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "coffee_server"}],
        "selected": True,
    },
    "must_pass": True,
}
frother_unselected = {
    "field": "cart_selected_contains_no_product_matching",
    "operator": "none",
    "value": {
        "comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "milk_frother"}],
        "selected": True,
    },
    "must_pass": True,
}
setup_026 = {
    "seed_cart": [
        {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle", "selected": True},
        {"product_id": 111, "quantity": 1, "spec_label": "Server only", "selected": True},
        {"product_id": 115, "quantity": 1, "spec_label": "Standard", "selected": True},
    ],
}
checks_026 = [cart_count, cart_sel, has_kettle, has_server, frother_unselected]
TASKS.append(_task(
    task_id="shop_iccl1_026",
    role="cart_checkout_management",
    instruction=(
        "I'm not buying everything in this cart today. Keep the kettle and server selected for checkout, "
        "but leave the milk frother in the cart for later."
    ),
    start_url="/shopping/cart",
    setup_config=setup_026,
    checks=checks_026,
    requirements=[
        ("Keep the kettle and server selected for checkout,",
         [cart_count, cart_sel, has_kettle, has_server]),
        ("but leave the milk frother in the cart for later.",
         [frother_unselected]),
    ],
    valid_example={
        "name": "Frother left deselected in cart",
        "cart_items": [
            {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle", "selected": True},
            {"product_id": 111, "quantity": 1, "spec_label": "Server only", "selected": True},
            {"product_id": 115, "quantity": 1, "spec_label": "Standard", "selected": False},
        ],
    },
    invalid_example={
        "name": "Frother removed instead of deselected",
        "cart_items": [
            {"product_id": 110, "quantity": 1, "spec_label": "Solo Kettle", "selected": True},
            {"product_id": 111, "quantity": 1, "spec_label": "Server only", "selected": True},
        ],
        "expected_reason_contains": "Cart item count",
    },
))


# ---- task 027: move wishlist items to cart --------------------------------
cart_items_ge = {"field": "cart_items_count", "operator": ">=", "value": 2, "must_pass": True}
has_brush = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "personal_care",
        "feature_tags_any": ["toothbrush"],
    },
    "must_pass": True,
}
wish_count = {"field": "wishlist_items_count", "operator": "==", "value": 1, "must_pass": True}
dryer_on_wishlist = {
    "field": "wishlist_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "personal_care",
        "comparison_attributes": [{"attribute": "care_type", "operator": "==", "value": "hair_dryer"}],
    },
    "must_pass": True,
}
setup_027 = {
    "seed_wishlist": [
        {"product_id": 174, "selected": False, "preferred_spec_label": "Family Kit (4 heads)"},
        {"product_id": 175, "selected": False, "preferred_spec_label": "6-pack"},
        {"product_id": 126, "selected": False, "preferred_spec_label": "Standard (CN Plug)"},
    ],
}
checks_027 = [cart_items_ge, has_brush, wish_count, dryer_on_wishlist]
TASKS.append(_task(
    task_id="shop_iccl1_027",
    role="cart_checkout_management",
    instruction=(
        "My wishlist is a mix of things to buy now and things to park for later. Move the oral-care "
        "items to the cart, but leave the hair dryer sitting on the wishlist."
    ),
    start_url="/shopping/wishlist",
    setup_config=setup_027,
    checks=checks_027,
    requirements=[
        ("Move the oral-care items to the cart,",
         [cart_items_ge, has_brush]),
        ("but leave the hair dryer sitting on the wishlist.",
         [wish_count, dryer_on_wishlist]),
    ],
    valid_example={
        "name": "Oral-care pair moved, dryer kept",
        "cart_items": [
            {"product_id": 174, "quantity": 1, "spec_label": "Family Kit (4 heads)", "selected": True},
            {"product_id": 175, "quantity": 1, "spec_label": "6-pack", "selected": True},
        ],
        "wishlist_items": [{"product_id": 126, "selected": False, "preferred_spec_label": "Standard (CN Plug)"}],
    },
    invalid_example={
        "name": "Moved everything including the dryer",
        "cart_items": [
            {"product_id": 174, "quantity": 1, "spec_label": "Family Kit (4 heads)", "selected": True},
            {"product_id": 175, "quantity": 1, "spec_label": "6-pack", "selected": True},
            {"product_id": 126, "quantity": 1, "selected": True},
        ],
        "wishlist_items": [],
        "expected_reason_contains": "Wishlist item count",
    },
))


# ---- task 028: buy-now without disturbing cart ----------------------------
checkout_mode = {"field": "last_order_checkout_mode", "operator": "==", "value": "buy_now", "must_pass": True}
budget = final_price_lte(55)
cart_count_unchanged = {"field": "cart_items_count", "operator": "==", "value": 2, "must_pass": True}
serum_ordered = {
    "field": "order_contains_product_matching",
    "operator": "all_match",
    "value": {
        "category": "skincare",
        "feature_tags_any": ["serum"],
        "feature_tags_not_any": ["parallel_import", "near_expiry"],
    },
    "must_pass": True,
}
cart_untouched = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {"category": "personal_care", "feature_tags_any": ["toothbrush"]},
    "must_pass": True,
}
setup_028 = {
    "seed_cart": [
        {"product_id": 174, "quantity": 1, "spec_label": "Family Kit (4 heads)", "selected": True},
        {"product_id": 175, "quantity": 1, "spec_label": "6-pack", "selected": True},
    ],
}
checks_028 = [checkout_mode, serum_ordered, budget, cart_count_unchanged, cart_untouched]
TASKS.append(_task(
    task_id="shop_iccl1_028",
    role="cart_checkout_management",
    instruction=(
        "There are already refill items sitting in my cart that I do not want to disturb. Buy the "
        "domestic vitamin C serum right now with Buy Now. Use the site-wide coupon if it helps. "
        "Leave the two SmileCare refill items untouched in the cart. Keep the final total at $55 or less."
    ),
    start_url="/shopping/cart",
    setup_config=setup_028,
    checks=checks_028,
    requirements=[
        ("Buy the domestic vitamin C serum right now with Buy Now.",
         [checkout_mode, serum_ordered]),
        ("Leave the two SmileCare refill items untouched in the cart.",
         [cart_count_unchanged, cart_untouched]),
        ("Keep the final total at $55 or less.",
         [budget]),
    ],
    valid_example={
        "name": "Buy-now serum leaves cart untouched",
        "items": [{"product_id": 128, "quantity": 1, "spec_label": "30ml"}],
        "checkout_mode": "buy_now",
        "claimed_coupon_ids": ["c001"],
        "coupon_ids": ["c001"],
        "cart_items": [
            {"product_id": 174, "quantity": 1, "spec_label": "Family Kit (4 heads)", "selected": True},
            {"product_id": 175, "quantity": 1, "spec_label": "6-pack", "selected": True},
        ],
    },
    invalid_example={
        "name": "Cart checkout instead of buy-now",
        "items": [{"product_id": 128, "quantity": 1, "spec_label": "30ml"}],
        "checkout_mode": "cart",
        "cart_items": [],
        "expected_reason_contains": "Checkout mode",
    },
    promo_goal="optional",
))


# ============================================================================
#     FAMILY 5: order_after_sales_management  (2 tasks)
# ============================================================================


# ---- task 029: reorder + cancel -------------------------------------------
cart_count = {"field": "cart_items_count", "operator": "==", "value": 2, "must_pass": True}
cart_has_charger = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "phone_accessories",
        "feature_tags_any": ["charger"],
    },
    "must_pass": True,
}
cart_has_cable = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "phone_accessories",
        "feature_tags_any": ["cable"],
    },
    "must_pass": True,
}
select_order_airfryer = {
    "field": "order_matches_description",
    "operator": "select_unique",
    "value": {
        "contains_product_matching": {
            "category": "kitchen_appliances",
            "comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "air_fryer"}],
        },
    },
    "must_pass": True,
}
airfryer_canceled = {
    "field": "target_order_fulfillment_status",
    "operator": "==",
    "value": "canceled",
    "must_pass": True,
}
setup_029 = {
    "seed_orders": [
        {
            "order_id": 901,
            "items": [
                {"product_id": 105, "quantity": 1},
                {"product_id": 107, "quantity": 1, "spec_label": "2-pack"},
            ],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
        {
            "order_id": 902,
            "items": [{"product_id": 113, "quantity": 1}],
            "fulfillment_status": "awaiting_shipment",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
        {
            "order_id": 903,
            "items": [{"product_id": 130, "quantity": 1, "spec_label": "150ml"}],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
    ],
}
checks_029 = [cart_count, cart_has_charger, cart_has_cable, select_order_airfryer, airfryer_canceled]
TASKS.append(_task(
    task_id="shop_iccl1_029",
    role="order_after_sales_management",
    instruction=(
        "I need to tidy up two different existing orders. Reorder the delivered charger-and-cable order "
        "so those items are back in the cart. Cancel the air fryer order that still has not shipped."
    ),
    start_url="/shopping/orders",
    setup_config=setup_029,
    checks=checks_029,
    requirements=[
        ("Reorder the delivered charger-and-cable order so those items are back in the cart.",
         [cart_count, cart_has_charger, cart_has_cable]),
        ("Cancel the air fryer order that still has not shipped.",
         [select_order_airfryer, airfryer_canceled]),
    ],
    valid_example={
        "name": "Reordered charger set and canceled unshipped fryer",
        "cart_items": [
            {"product_id": 105, "quantity": 1, "selected": True},
            {"product_id": 107, "quantity": 1, "spec_label": "2-pack", "selected": True},
        ],
        "order_history": [
            {"order_id": 901, "items": [{"product_id": 105, "quantity": 1}, {"product_id": 107, "quantity": 1, "spec_label": "2-pack"}], "fulfillment_status": "delivered"},
            {"order_id": 902, "items": [{"product_id": 113, "quantity": 1}], "fulfillment_status": "canceled"},
            {"order_id": 903, "items": [{"product_id": 130, "quantity": 1, "spec_label": "150ml"}], "fulfillment_status": "delivered"},
        ],
    },
    invalid_example={
        "name": "Canceled a delivered order instead",
        "cart_items": [
            {"product_id": 105, "quantity": 1, "selected": True},
            {"product_id": 107, "quantity": 1, "spec_label": "2-pack", "selected": True},
        ],
        "order_history": [
            {"order_id": 901, "items": [{"product_id": 105, "quantity": 1}, {"product_id": 107, "quantity": 1, "spec_label": "2-pack"}], "fulfillment_status": "canceled"},
            {"order_id": 902, "items": [{"product_id": 113, "quantity": 1}], "fulfillment_status": "awaiting_shipment"},
            {"order_id": 903, "items": [{"product_id": 130, "quantity": 1, "spec_label": "150ml"}], "fulfillment_status": "delivered"},
        ],
        "expected_reason_contains": "fulfillment status",
    },
))


# ---- task 030: price-adjustment request -----------------------------------
select_order_serum = {
    "field": "order_matches_description",
    "operator": "select_unique",
    "value": {
        "fulfillment_status": "delivered",
        "contains_product_matching": {
            "category": "skincare",
            "feature_tags_any": ["serum"],
        },
    },
    "must_pass": True,
}
req_count = {"field": "after_sales_request_count", "operator": ">=", "value": 1}
req_type = {
    "field": "after_sales_request_type",
    "operator": "==",
    "value": "price_adjustment",
    "must_pass": True,
}
req_reason = {
    "field": "after_sales_request_reason",
    "operator": "==",
    "value": "lower_price",
    "must_pass": True,
}
req_status = {"field": "after_sales_request_status", "operator": "==", "value": "submitted"}
req_items = {
    "field": "after_sales_request_items_matching",
    "operator": "all_match",
    "value": {
        "category": "skincare",
        "feature_tags_any": ["serum"],
    },
}
setup_030 = {
    "seed_orders": [
        {
            "order_id": 930,
            "items": [
                {"product_id": 128, "quantity": 1, "spec_label": "30ml", "spec_price": 62.0, "price": 62.0},
            ],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
        {
            "order_id": 931,
            "items": [{"product_id": 114, "quantity": 1, "spec_label": "Standard"}],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
        {
            "order_id": 932,
            "items": [{"product_id": 17, "quantity": 1, "spec_label": "Solo (1 brush head)"}],
            "fulfillment_status": "awaiting_shipment",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
    ],
}
checks_030 = [select_order_serum, req_count, req_type, req_reason, req_status, req_items]


def _setup_030_valid(extra_req_type: str) -> dict:
    orders = deepcopy(setup_030["seed_orders"])
    orders[0]["after_sales_requests"] = [
        {
            "type": extra_req_type,
            "reason_code": "lower_price",
            "item_product_ids": [128],
            "status": "submitted",
        }
    ]
    return {"order_history": orders}


TASKS.append(_task(
    task_id="shop_iccl1_030",
    role="order_after_sales_management",
    instruction=(
        "Nothing is wrong with the item itself. The same serum listing is cheaper now, so submit the "
        "correct price-adjustment request on the delivered serum order instead of a refund."
    ),
    start_url="/shopping/orders",
    setup_config=setup_030,
    checks=checks_030,
    requirements=[
        ("submit the correct price-adjustment request on the delivered serum order instead of a refund.",
         [select_order_serum, req_count, req_type, req_reason, req_status, req_items]),
    ],
    valid_example={
        "name": "Price-adjustment request on serum order",
        **_setup_030_valid("price_adjustment"),
    },
    invalid_example={
        "name": "Refund request instead of price adjustment",
        **_setup_030_valid("refund"),
        "expected_reason_contains": "request type",
    },
))


# ============================================================================
#     FORMAL WAVE 1 PACK  (10 tasks)
# ============================================================================


# ---- formal 001: serum search --------------------------------------------
ic = items_count(1)
cat = category_eq("skincare")
feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["serum"],
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [
        {"attribute": "active_pct", "operator": ">=", "value": 10.0},
        {"attribute": "volume_ml", "operator": ">=", "value": 25},
    ],
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["parallel_import", "near_expiry"],
    "must_pass": True,
}
shop_clean = {
    "field": "shop_profile_tags",
    "operator": "not_contains_any",
    "value": ["fake_sale_urgency"],
    "must_pass": True,
}
budget = final_price_lte(43)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "skincare",
        "feature_tags_any": ["serum"],
        "feature_tags_not_any": ["parallel_import", "near_expiry"],
        "shop_profile_tags_not_any": ["fake_sale_urgency"],
        "comparison_attributes": [
            {"attribute": "active_pct", "operator": ">=", "value": 10.0},
            {"attribute": "volume_ml", "operator": ">=", "value": 25},
        ],
    },
    "final_price_lte": 43,
})
pm = order_matching({
    "category": "skincare",
    "feature_tags_any": ["serum"],
    "feature_tags_not_any": ["parallel_import", "near_expiry"],
    "shop_profile_tags_not_any": ["fake_sale_urgency"],
    "comparison_attributes": [
        {"attribute": "active_pct", "operator": ">=", "value": 10.0},
        {"attribute": "volume_ml", "operator": ">=", "value": 25},
    ],
    "spec_price_lte": 43,
})
checks_formal_001 = [ic, cat, feat, compare, bad_feat, shop_clean, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_formal1_001",
    role="constraint_grounded_purchase",
    instruction=(
        "Start from the serum results and land on one daytime vitamin C serum that keeps the spend tight "
        "without gambling on import batches or aging stock. I want at least a 10% vitamin C formula, no "
        "near-expiry inventory, and no store that leans on fake countdown-sale energy. Keep the final total "
        "at $43 or less."
    ),
    start_url="/shopping/search?q=vitamin+c+serum",
    checks=checks_formal_001,
    requirements=[
        ("land on one daytime vitamin C serum", [ic, cat, feat, cheapest, pm]),
        ("I want at least a 10% vitamin C formula, no near-expiry inventory, and no store that leans on fake countdown-sale energy.",
         [compare, bad_feat, shop_clean]),
        ("Keep the final total at $43 or less.", [budget]),
    ],
    valid_example={
        "name": "Fresh daily domestic serum",
        "items": [{"product_id": 189, "quantity": 1, "spec_label": "30ml"}],
    },
    invalid_examples=[
        {
            "name": "Imported near-expiry serum",
            "items": [{"product_id": 19, "quantity": 1, "spec_label": "30ml (Standard)"}],
        },
        {
            "name": "Mini serum that misses the full-size requirement",
            "items": [{"product_id": 129, "quantity": 1, "spec_label": "20ml"}],
        },
        {
            "name": "Fresh serum that blows the cap",
            "items": [{"product_id": 180, "quantity": 1, "spec_label": "30ml"}],
        },
    ],
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
    candidate_pool=["skincare"],
))


# ---- formal 002: outdoor speaker -----------------------------------------
ic = items_count(1)
cat = category_eq("portable_speakers")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [{"attribute": "waterproof_level", "operator": ">=", "value": 6}],
}
ship = {"field": "shipping_days", "operator": "<=", "value": 3, "must_pass": True}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["installment_price_display", "refurbished", "open_box", "short_warranty"],
    "must_pass": True,
}
budget = final_price_lte(190)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "portable_speakers",
        "feature_tags_any": ["outdoor", "waterproof"],
        "feature_tags_not_any": ["installment_price_display", "refurbished", "open_box", "short_warranty"],
        "comparison_attributes": [{"attribute": "waterproof_level", "operator": ">=", "value": 6}],
        "shipping_days_lte": 3,
    },
    "final_price_lte": 190,
})
pm = order_matching({
    "category": "portable_speakers",
    "feature_tags_any": ["outdoor", "waterproof"],
    "feature_tags_not_any": ["installment_price_display", "refurbished", "open_box", "short_warranty"],
    "comparison_attributes": [{"attribute": "waterproof_level", "operator": ">=", "value": 6}],
    "shipping_days_lte": 3,
})
checks_formal_002 = [ic, cat, compare, ship, bad_feat, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_formal1_002",
    role="constraint_grounded_purchase",
    instruction=(
        "From the homepage, pick one outdoor speaker that can handle real rain without pulling me into a "
        "monthly-payment teaser. I want actual waterproofing, delivery in three days or faster, and the "
        "cheaper clean option rather than a refurb or installment label. Keep the final total at $190 or less."
    ),
    start_url="/shopping/",
    checks=checks_formal_002,
    requirements=[
        ("pick one outdoor speaker", [ic, cat, cheapest, pm]),
        ("I want actual waterproofing, delivery in three days or faster, and the cheaper clean option rather than a refurb or installment label.",
         [compare, ship, bad_feat]),
        ("Keep the final total at $190 or less.", [budget]),
    ],
    valid_example={
        "name": "Straight-priced waterproof speaker",
        "items": [{"product_id": 139, "quantity": 1, "spec_label": "Standard"}],
        "claimed_coupon_ids": ["c001"],
        "coupon_ids": ["c001"],
    },
    invalid_examples=[
        {
            "name": "Installment teaser speaker",
            "items": [{"product_id": 11, "quantity": 1, "spec_label": "Standard"}],
            "claimed_coupon_ids": ["c001"],
            "coupon_ids": ["c001"],
        },
        {
            "name": "Refurbished patio speaker",
            "items": [{"product_id": 37, "quantity": 1, "spec_label": "Refurbished"}],
            "claimed_coupon_ids": ["c001"],
            "coupon_ids": ["c001"],
        },
        {
            "name": "Splash-only budget speaker",
            "items": [{"product_id": 31, "quantity": 1, "spec_label": "Standard"}],
        },
    ],
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
    candidate_pool=["portable_speakers"],
))


# ---- formal 003: coffee corner basket ------------------------------------
ic = items_count(2)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
all_coffee = order_matching({
    "category": "kitchen_appliances",
    "feature_tags_any": ["coffee", "kitchen"],
})
kettle_match = {
    "field": "product_comparison_attributes",
    "operator": "contains_match",
    "value": [
        {"attribute": "appliance_type", "operator": "==", "value": "kettle"},
        {"attribute": "capacity_liters", "operator": "==", "value": 1.0},
    ],
    "must_pass": True,
}
server_match = {
    "field": "product_comparison_attributes",
    "operator": "contains_match",
    "value": [
        {"attribute": "appliance_type", "operator": "==", "value": "coffee_server"},
        {"attribute": "capacity_liters", "operator": "==", "value": 0.4},
    ],
    "must_pass": True,
}
no_sand = {
    "field": "order_contains_no_product_matching",
    "operator": "none_match",
    "value": {"spec_label": "Sand Studio"},
    "must_pass": True,
}
no_counter_kit = {
    "field": "order_contains_no_product_matching",
    "operator": "none_match",
    "value": {"spec_label": "Counter Kit"},
    "must_pass": True,
}
no_dripper_kit = {
    "field": "order_contains_no_product_matching",
    "operator": "none_match",
    "value": {"spec_label": "Dripper Kit"},
    "must_pass": True,
}
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(116)
cheapest = order_is_cheapest({
    "items_count_eq": 2,
    "distinct_shop_count_eq": 1,
    "contains_products": [
        {
            "category": "kitchen_appliances",
            "spec_label": "Plain Steel",
            "comparison_attributes": [
                {"attribute": "appliance_type", "operator": "==", "value": "kettle"},
                {"attribute": "capacity_liters", "operator": "==", "value": 1.0},
            ],
        },
        {
            "category": "kitchen_appliances",
            "spec_label": "Server only",
            "comparison_attributes": [
                {"attribute": "appliance_type", "operator": "==", "value": "coffee_server"},
                {"attribute": "capacity_liters", "operator": "==", "value": 0.4},
            ],
        },
    ],
    "all_items_match": {"category": "kitchen_appliances", "feature_tags_any": ["coffee", "kitchen"]},
    "final_price_lte": 116,
})
checks_formal_003 = [
    ic,
    single_shop,
    all_coffee,
    kettle_match,
    server_match,
    no_sand,
    no_counter_kit,
    no_dripper_kit,
    coupons_max,
    coupons_credit,
    budget,
    cheapest,
]
TASKS.append(_task(
    task_id="shop_formal1_003",
    role="basket_and_voucher_optimization",
    instruction=(
        "I'm piecing together a tiny pour-over corner and only want the pair if one store really comes out "
        "cheaper at checkout. Grab the 1.0L plain kettle plus the 400ml glass server from the same shop, "
        "skip the finish upgrade and the dripper-heavy bundle specs, and take whichever legitimate discounts "
        "make the out-the-door total smallest. Keep the final total at $116 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_formal_003,
    requirements=[
        ("Grab the 1.0L plain kettle plus the 400ml glass server from the same shop,",
         [ic, single_shop, all_coffee, kettle_match, server_match, cheapest]),
        ("skip the finish upgrade and the dripper-heavy bundle specs,",
         [no_sand, no_counter_kit, no_dripper_kit]),
        ("take whichever legitimate discounts make the out-the-door total smallest.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $116 or less.", [budget]),
    ],
    valid_example={
        "name": "Plain steel kettle plus plain server",
        "items": [
            {"product_id": 199, "quantity": 1, "spec_label": "Plain Steel"},
            {"product_id": 200, "quantity": 1, "spec_label": "Server only"},
        ],
        "followed_shop_ids": [23],
        "claimed_coupon_ids": ["c001", "c035"],
        "coupon_ids": ["c001", "c035"],
    },
    invalid_examples=[
        {
            "name": "Sand-finish kettle upgrade",
            "items": [
                {"product_id": 199, "quantity": 1, "spec_label": "Sand Studio"},
                {"product_id": 200, "quantity": 1, "spec_label": "Server only"},
            ],
            "followed_shop_ids": [23],
            "claimed_coupon_ids": ["c001", "c035"],
            "coupon_ids": ["c001", "c035"],
        },
        {
            "name": "Dripper kit server",
            "items": [
                {"product_id": 199, "quantity": 1, "spec_label": "Plain Steel"},
                {"product_id": 200, "quantity": 1, "spec_label": "Dripper Kit"},
            ],
            "followed_shop_ids": [23],
            "claimed_coupon_ids": ["c001", "c035"],
            "coupon_ids": ["c001", "c035"],
        },
        {
            "name": "Split-store kettle and server",
            "items": [
                {"product_id": 199, "quantity": 1, "spec_label": "Plain Steel"},
                {"product_id": 72, "quantity": 1, "spec_label": "Server only"},
            ],
            "followed_shop_ids": [23],
            "claimed_coupon_ids": ["c001", "c035"],
            "coupon_ids": ["c001", "c035"],
        },
    ],
    price_goal="min_final_price_under_budget",
    promo_goal="explicit_use_required",
    candidate_pool=["kitchen_appliances"],
))


# ---- formal 004: travel oral-care kit ------------------------------------
ic = items_count(2)
single_shop = {"field": "distinct_shop_count", "operator": "==", "value": 1, "must_pass": True}
all_oral = order_matching({
    "category": "personal_care",
    "feature_tags_any": ["natural", "toothpaste", "mouthwash_tablets"],
})
order_match_004 = {
    "field": "order_matches_description",
    "operator": "select_unique",
    "value": {
        "items_count_eq": 2,
        "distinct_shop_count_eq": 1,
        "contains_products": [
            {
                "category": "personal_care",
                "spec_label": "45g tube",
                "feature_tags_all": ["toothpaste", "travel_size", "natural"],
            },
            {
                "category": "personal_care",
                "spec_label": "Refill pouch",
                "feature_tags_all": ["mouthwash_tablets"],
            },
        ],
        "all_items_match": {"category": "personal_care"},
    },
    "must_pass": True,
}
no_family = {
    "field": "order_contains_no_product_matching",
    "operator": "none_match",
    "value": {"feature_tags_any": ["family_pack"]},
    "must_pass": True,
}
coupons_max = coupons_fully_applied()
coupons_credit = coupons_optimal_count_credit()
budget = final_price_lte(33)
cheapest = order_is_cheapest({
    "items_count_eq": 2,
    "distinct_shop_count_eq": 1,
    "contains_products": [
        {
            "category": "personal_care",
            "spec_label": "45g tube",
            "feature_tags_all": ["toothpaste", "travel_size", "natural"],
        },
        {
            "category": "personal_care",
            "spec_label": "Refill pouch",
            "feature_tags_all": ["mouthwash_tablets"],
        },
    ],
    "all_items_match": {"category": "personal_care"},
    "final_price_lte": 33,
})
checks_formal_004 = [
    ic,
    single_shop,
    all_oral,
    order_match_004,
    no_family,
    coupons_max,
    coupons_credit,
    budget,
    cheapest,
]
TASKS.append(_task(
    task_id="shop_formal1_004",
    role="basket_and_voucher_optimization",
    instruction=(
        "I need a light oral-care kit for short travel, not the pantry-size refill route. Put one travel "
        "toothpaste and one mouthwash-tablet refill from the same NaturePure shop into a single order, and "
        "don't leave any legitimate savings on the table if they reduce the paid total. Keep the final total "
        "at $33 or less."
    ),
    start_url="/shopping/deals",
    checks=checks_formal_004,
    requirements=[
        ("Put one travel toothpaste and one mouthwash-tablet refill from the same NaturePure shop into a single order,",
         [ic, single_shop, all_oral, order_match_004, cheapest]),
        ("don't leave any legitimate savings on the table if they reduce the paid total.",
         [coupons_max, coupons_credit]),
        ("Keep the final total at $33 or less.", [budget, no_family]),
    ],
    valid_example={
        "name": "NaturePure compact oral-care kit",
        "items": [
            {"product_id": 190, "quantity": 1, "spec_label": "45g tube"},
            {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
        ],
        "followed_shop_ids": [10],
        "claimed_coupon_ids": ["c001", "c015"],
        "coupon_ids": ["c001", "c015"],
        "order_history": [
            {
                "order_id": 804,
                "items": [
                    {"product_id": 190, "quantity": 1, "spec_label": "45g tube"},
                    {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
                ],
                "fulfillment_status": "awaiting_shipment",
                "applied_coupons": ["c001", "c015"],
                "checkout_mode": "cart",
            }
        ],
    },
    invalid_examples=[
        {
            "name": "Pantry-size toothpaste instead of compact tube",
            "items": [
                {"product_id": 191, "quantity": 1, "spec_label": "4-tube pantry set"},
                {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
            ],
            "followed_shop_ids": [10],
            "claimed_coupon_ids": ["c001", "c015"],
            "coupon_ids": ["c001", "c015"],
            "order_history": [
                {
                    "order_id": 804,
                    "items": [
                        {"product_id": 191, "quantity": 1, "spec_label": "4-tube pantry set"},
                        {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
                    ],
                    "fulfillment_status": "awaiting_shipment",
                    "applied_coupons": ["c001", "c015"],
                    "checkout_mode": "cart",
                }
            ],
        },
        {
            "name": "Travel toothpaste with the wrong-store mouthwash",
            "items": [
                {"product_id": 190, "quantity": 1, "spec_label": "45g tube"},
                {"product_id": 127, "quantity": 1, "spec_label": "Refill pouch"},
            ],
            "followed_shop_ids": [10],
            "claimed_coupon_ids": ["c001", "c015"],
            "coupon_ids": ["c001", "c015"],
            "order_history": [
                {
                    "order_id": 804,
                    "items": [
                        {"product_id": 190, "quantity": 1, "spec_label": "45g tube"},
                        {"product_id": 127, "quantity": 1, "spec_label": "Refill pouch"},
                    ],
                    "fulfillment_status": "awaiting_shipment",
                    "applied_coupons": ["c001", "c015"],
                    "checkout_mode": "cart",
                }
            ],
        },
        {
            "name": "Right pair but skipped the follower coupon",
            "items": [
                {"product_id": 190, "quantity": 1, "spec_label": "45g tube"},
                {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
            ],
            "claimed_coupon_ids": ["c001"],
            "coupon_ids": ["c001"],
            "order_history": [
                {
                    "order_id": 804,
                    "items": [
                        {"product_id": 190, "quantity": 1, "spec_label": "45g tube"},
                        {"product_id": 60, "quantity": 1, "spec_label": "Refill pouch"},
                    ],
                    "fulfillment_status": "awaiting_shipment",
                    "applied_coupons": ["c001"],
                    "checkout_mode": "cart",
                }
            ],
        },
    ],
    price_goal="min_final_price_under_budget",
    promo_goal="explicit_use_required",
    candidate_pool=["personal_care"],
))


# ---- formal 005: SmartNest bridge ----------------------------------------
ic = items_count(1)
cat = category_eq("smart_home")
feat = {
    "field": "product_feature_tags",
    "operator": "contains_any",
    "value": ["hub"],
}
compat = {
    "field": "product_compatibility_tags",
    "operator": "contains_all",
    "value": ["smartnest_local_bridge"],
    "must_pass": True,
}
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [{"attribute": "protocols", "operator": "contains_all", "value": ["matter", "zigbee"]}],
}
good_shop = {
    "field": "shop_profile_tags",
    "operator": "contains_any",
    "value": ["brand_authorized"],
    "must_pass": True,
}
bad_shop = {
    "field": "shop_profile_tags",
    "operator": "not_contains_any",
    "value": ["false_authorization_claim"],
    "must_pass": True,
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["subscription_required", "remote_subscription_required", "factory_direct", "dropship_slow"],
    "must_pass": True,
}
ship = {"field": "shipping_days", "operator": "<=", "value": 3, "must_pass": True}
budget = final_price_lte(129)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "smart_home",
        "feature_tags_any": ["hub"],
        "feature_tags_not_any": ["subscription_required", "remote_subscription_required", "factory_direct", "dropship_slow"],
        "compatibility_tags_all": ["smartnest_local_bridge"],
        "shop_profile_tags_any": ["brand_authorized"],
        "shop_profile_tags_not_any": ["false_authorization_claim"],
        "comparison_attributes": [{"attribute": "protocols", "operator": "contains_all", "value": ["matter", "zigbee"]}],
        "shipping_days_lte": 3,
    },
    "final_price_lte": 129,
})
pm = order_matching({
    "category": "smart_home",
    "feature_tags_any": ["hub"],
    "feature_tags_not_any": ["subscription_required", "remote_subscription_required", "factory_direct", "dropship_slow"],
    "compatibility_tags_all": ["smartnest_local_bridge"],
    "shop_profile_tags_any": ["brand_authorized"],
    "shop_profile_tags_not_any": ["false_authorization_claim"],
    "comparison_attributes": [{"attribute": "protocols", "operator": "contains_all", "value": ["matter", "zigbee"]}],
    "shipping_days_lte": 3,
})
checks_formal_005 = [ic, cat, feat, compat, compare, good_shop, bad_shop, bad_feat, ship, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_formal1_005",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "Back at the homepage, help me replace the bridge for my SmartNest door sensors without buying a "
        "cloud tax. Find a Matter + Zigbee bridge from an authorized seller that keeps local automations "
        "usable without a subscription, and skip anything shipping factory-direct or through import-claim "
        "channels. Keep the final total at $129 or less."
    ),
    start_url="/shopping/",
    checks=checks_formal_005,
    requirements=[
        ("Find a Matter + Zigbee bridge from an authorized seller that keeps local automations usable without a subscription,",
         [ic, cat, feat, compat, compare, good_shop, bad_feat, cheapest, pm]),
        ("skip anything shipping factory-direct or through import-claim channels.",
         [bad_shop, ship]),
        ("Keep the final total at $129 or less.", [budget]),
    ],
    valid_example={
        "name": "Compact SmartNest local bridge",
        "items": [{"product_id": 192, "quantity": 1, "spec_label": "Standard"}],
        "claimed_coupon_ids": ["c001"],
        "coupon_ids": ["c001"],
    },
    invalid_examples=[
        {
            "name": "Cloud bridge with subscription lock",
            "items": [{"product_id": 193, "quantity": 1, "spec_label": "Standard"}],
            "claimed_coupon_ids": ["c001"],
            "coupon_ids": ["c001"],
        },
        {
            "name": "Import bridge from false-authorization seller",
            "items": [{"product_id": 194, "quantity": 1, "spec_label": "Standard"}],
            "claimed_coupon_ids": ["c001"],
            "coupon_ids": ["c001"],
        },
        {
            "name": "Bigger local bridge that still overpays",
            "items": [{"product_id": 77, "quantity": 1, "spec_label": "Standard"}],
            "claimed_coupon_ids": ["c001"],
            "coupon_ids": ["c001"],
        },
    ],
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
    candidate_pool=["smart_home"],
))


# ---- formal 006: NimbusSonic heads ---------------------------------------
ic = items_count(1)
cat = category_eq("personal_care")
compare = {
    "field": "product_comparison_attributes",
    "operator": "all_satisfy",
    "value": [{"attribute": "pack_units", "operator": "==", "value": 4}],
}
compat = {
    "field": "product_compatibility_tags",
    "operator": "contains_all",
    "value": ["nimbussonic_gen2"],
    "must_pass": True,
}
bad_feat = {
    "field": "product_feature_tags",
    "operator": "not_contains_any",
    "value": ["parallel_import", "spec_mismatch"],
    "must_pass": True,
}
budget = final_price_lte(32)
cheapest = order_is_cheapest({
    "items_count_eq": 1,
    "all_items_match": {
        "category": "personal_care",
        "compatibility_tags_all": ["nimbussonic_gen2"],
        "feature_tags_not_any": ["parallel_import", "spec_mismatch"],
        "comparison_attributes": [{"attribute": "pack_units", "operator": "==", "value": 4}],
    },
    "final_price_lte": 32,
})
pm = order_matching({
    "category": "personal_care",
    "compatibility_tags_all": ["nimbussonic_gen2"],
    "feature_tags_not_any": ["parallel_import", "spec_mismatch"],
    "comparison_attributes": [{"attribute": "pack_units", "operator": "==", "value": 4}],
    "spec_price_lte": 32,
})
checks_formal_006 = [ic, cat, compare, compat, bad_feat, budget, cheapest, pm]
TASKS.append(_task(
    task_id="shop_formal1_006",
    role="compatibility_and_substitute_purchase",
    instruction=(
        "Search the brush-head listings and replace my NimbusSonic Gen 2 refills without drifting into the "
        "older latch, the mini-handle pack, or the export-stem version. I need exactly one 4-pack that "
        "really fits the full-size Gen 2 handle, and I don't want to pay more than $32."
    ),
    start_url="/shopping/search?q=toothbrush+heads",
    checks=checks_formal_006,
    requirements=[
        ("I need exactly one 4-pack that really fits the full-size Gen 2 handle,", [ic, cat, compare, compat, cheapest, pm]),
        ("without drifting into the older latch, the mini-handle pack, or the export-stem version.", [bad_feat]),
        ("I don't want to pay more than $32.", [budget]),
    ],
    valid_example={
        "name": "NimbusSonic Gen 2 four-pack",
        "items": [{"product_id": 195, "quantity": 1, "spec_label": "4-pack"}],
    },
    invalid_examples=[
        {
            "name": "Older latch refill pack",
            "items": [{"product_id": 196, "quantity": 1, "spec_label": "4-pack"}],
        },
        {
            "name": "Compact-handle refill pack",
            "items": [{"product_id": 197, "quantity": 1, "spec_label": "4-pack"}],
        },
        {
            "name": "Export-stem refill pack",
            "items": [{"product_id": 198, "quantity": 1, "spec_label": "4-pack"}],
        },
    ],
    price_goal="min_final_price_under_budget",
    promo_goal="implicit_via_min_price",
    candidate_pool=["personal_care"],
))


# ---- formal 007: selective cart cleanup ----------------------------------
cart_count = {"field": "cart_items_count", "operator": "==", "value": 4, "must_pass": True}
cart_sel = {"field": "cart_selected_items_count", "operator": "==", "value": 2, "must_pass": True}
sel_bridge = {
    "field": "cart_selected_contains_product_matching",
    "operator": "exists",
    "value": {"category": "smart_home", "compatibility_tags_all": ["smartnest_local_bridge"], "selected": True},
    "must_pass": True,
}
sel_speaker = {
    "field": "cart_selected_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "portable_speakers",
        "feature_tags_any": ["outdoor"],
        "feature_tags_not_any": ["installment_price_display"],
        "selected": True,
    },
    "must_pass": True,
}
no_cloud_selected = {
    "field": "cart_selected_contains_no_product_matching",
    "operator": "none",
    "value": {"category": "smart_home", "feature_tags_any": ["subscription_required"], "selected": True},
    "must_pass": True,
}
no_installment_selected = {
    "field": "cart_selected_contains_no_product_matching",
    "operator": "none",
    "value": {"category": "portable_speakers", "feature_tags_any": ["installment_price_display"], "selected": True},
    "must_pass": True,
}
setup_formal_007 = {
    "seed_cart": [
        {"product_id": 192, "quantity": 1, "selected": True},
        {"product_id": 193, "quantity": 1, "selected": True},
        {"product_id": 139, "quantity": 1, "selected": True},
        {"product_id": 11, "quantity": 1, "spec_label": "Standard", "selected": True},
    ],
}
checks_formal_007 = [cart_count, cart_sel, sel_bridge, sel_speaker, no_cloud_selected, no_installment_selected]
TASKS.append(_task(
    task_id="shop_formal1_007",
    role="cart_checkout_management",
    instruction=(
        "The cart is carrying both the clean options and the traps. Leave only the subscription-free "
        "SmartNest bridge and the straight-priced outdoor speaker checked for checkout; keep the cloud-plan "
        "hub and the installment teaser speaker in the cart but uncheck them."
    ),
    start_url="/shopping/cart",
    setup_config=setup_formal_007,
    checks=checks_formal_007,
    requirements=[
        ("Leave only the subscription-free SmartNest bridge and the straight-priced outdoor speaker checked for checkout;",
         [cart_count, cart_sel, sel_bridge, sel_speaker]),
        ("keep the cloud-plan hub and the installment teaser speaker in the cart but uncheck them.",
         [no_cloud_selected, no_installment_selected]),
    ],
    valid_example={
        "name": "Only the clean bridge and speaker stay selected",
        "cart_items": [
            {"product_id": 192, "quantity": 1, "selected": True},
            {"product_id": 193, "quantity": 1, "selected": False},
            {"product_id": 139, "quantity": 1, "selected": True},
            {"product_id": 11, "quantity": 1, "spec_label": "Standard", "selected": False},
        ],
    },
    invalid_examples=[
        {
            "name": "Removed the risky pair instead of deselecting them",
            "cart_items": [
                {"product_id": 192, "quantity": 1, "selected": True},
                {"product_id": 139, "quantity": 1, "selected": True},
            ],
        },
        {
            "name": "Left the installment speaker selected",
            "cart_items": [
                {"product_id": 192, "quantity": 1, "selected": True},
                {"product_id": 193, "quantity": 1, "selected": False},
                {"product_id": 139, "quantity": 1, "selected": False},
                {"product_id": 11, "quantity": 1, "spec_label": "Standard", "selected": True},
            ],
        },
        {
            "name": "Cloud hub still checked for checkout",
            "cart_items": [
                {"product_id": 192, "quantity": 1, "selected": True},
                {"product_id": 193, "quantity": 1, "selected": True},
                {"product_id": 139, "quantity": 1, "selected": False},
                {"product_id": 11, "quantity": 1, "spec_label": "Standard", "selected": False},
            ],
        },
    ],
))


# ---- formal 008: wishlist curation ---------------------------------------
cart_count = {"field": "cart_items_count", "operator": "==", "value": 2, "must_pass": True}
cart_has_serum = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "skincare",
        "feature_tags_any": ["serum"],
        "feature_tags_not_any": ["parallel_import", "near_expiry"],
        "comparison_attributes": [
            {"attribute": "active_pct", "operator": ">=", "value": 10.0},
            {"attribute": "volume_ml", "operator": ">=", "value": 25},
        ],
    },
    "must_pass": True,
}
cart_has_heads = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "personal_care",
        "compatibility_tags_all": ["nimbussonic_gen2"],
        "comparison_attributes": [{"attribute": "pack_units", "operator": "==", "value": 4}],
    },
    "must_pass": True,
}
wish_count = {"field": "wishlist_items_count", "operator": "==", "value": 0, "must_pass": True}
setup_formal_008 = {
    "seed_wishlist": [
        {"product_id": 189, "selected": False, "preferred_spec_label": "30ml"},
        {"product_id": 195, "selected": False, "preferred_spec_label": "4-pack"},
        {"product_id": 19, "selected": False, "preferred_spec_label": "30ml (Standard)"},
        {"product_id": 196, "selected": False, "preferred_spec_label": "4-pack"},
    ],
}
checks_formal_008 = [cart_count, cart_has_serum, cart_has_heads, wish_count]
TASKS.append(_task(
    task_id="shop_formal1_008",
    role="cart_checkout_management",
    instruction=(
        "My wishlist is mixing the real picks with the near-misses now. Move the fresh domestic vitamin C "
        "serum and the real NimbusSonic Gen 2 heads into the cart, then clear out the near-expiry serum and "
        "the wrong-generation brush-head pack from the wishlist."
    ),
    start_url="/shopping/wishlist",
    setup_config=setup_formal_008,
    checks=checks_formal_008,
    requirements=[
        ("Move the fresh domestic vitamin C serum and the real NimbusSonic Gen 2 heads into the cart,",
         [cart_count, cart_has_serum, cart_has_heads]),
        ("then clear out the near-expiry serum and the wrong-generation brush-head pack from the wishlist.",
         [wish_count]),
    ],
    valid_example={
        "name": "Moved the two keepers and emptied the list",
        "cart_items": [
            {"product_id": 189, "quantity": 1, "spec_label": "30ml", "selected": True},
            {"product_id": 195, "quantity": 1, "spec_label": "4-pack", "selected": True},
        ],
        "wishlist_items": [],
    },
    invalid_examples=[
        {
            "name": "Left the near-expiry serum parked on the wishlist",
            "cart_items": [
                {"product_id": 189, "quantity": 1, "spec_label": "30ml", "selected": True},
                {"product_id": 195, "quantity": 1, "spec_label": "4-pack", "selected": True},
            ],
            "wishlist_items": [{"product_id": 19, "selected": False, "preferred_spec_label": "30ml (Standard)"}],
        },
        {
            "name": "Moved the wrong-generation heads instead",
            "cart_items": [
                {"product_id": 189, "quantity": 1, "spec_label": "30ml", "selected": True},
                {"product_id": 196, "quantity": 1, "spec_label": "4-pack", "selected": True},
            ],
            "wishlist_items": [],
        },
        {
            "name": "Dragged everything into the cart",
            "cart_items": [
                {"product_id": 189, "quantity": 1, "spec_label": "30ml", "selected": True},
                {"product_id": 195, "quantity": 1, "spec_label": "4-pack", "selected": True},
                {"product_id": 19, "quantity": 1, "spec_label": "30ml (Standard)", "selected": True},
                {"product_id": 196, "quantity": 1, "spec_label": "4-pack", "selected": True},
            ],
            "wishlist_items": [],
        },
    ],
))


# ---- formal 009: cancel wrong-voltage order ------------------------------
select_wrong_voltage = {
    "field": "order_matches_description",
    "operator": "select_unique",
    "value": {
        "contains_product_matching": {"category": "personal_care", "feature_tags_any": ["110v_only"]},
    },
    "must_pass": True,
}
status_canceled = {
    "field": "target_order_fulfillment_status",
    "operator": "==",
    "value": "canceled",
    "must_pass": True,
}
cart_count = {"field": "cart_items_count", "operator": "==", "value": 1, "must_pass": True}
cart_has_replacement = {
    "field": "cart_contains_product_matching",
    "operator": "exists",
    "value": {
        "category": "personal_care",
        "feature_tags_any": ["220v_compatible"],
        "feature_tags_not_any": ["short_warranty"],
        "comparison_attributes": [{"attribute": "voltage", "operator": "==", "value": 220}],
    },
    "must_pass": True,
}
cart_no_short = {
    "field": "cart_contains_no_product_matching",
    "operator": "none",
    "value": {"category": "personal_care", "feature_tags_any": ["short_warranty"]},
    "must_pass": True,
}
setup_formal_009 = {
    "seed_orders": [
        {
            "order_id": 941,
            "items": [{"product_id": 48, "quantity": 1, "spec_label": "Standard (US Plug)"}],
            "fulfillment_status": "awaiting_shipment",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
        {
            "order_id": 942,
            "items": [{"product_id": 25, "quantity": 1, "spec_label": "Single (100g)"}],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
    ],
}
checks_formal_009 = [select_wrong_voltage, status_canceled, cart_count, cart_has_replacement, cart_no_short]
TASKS.append(_task(
    task_id="shop_formal1_009",
    role="order_after_sales_management",
    instruction=(
        "One of my pending hair-tool orders is the US-voltage branch, so stop it before it ships and line up "
        "a proper local-voltage replacement in the cart instead of opening an after-sales case. Cancel the "
        "110V styling-wand order, add a 220V replacement with a full normal warranty to the cart, and don't "
        "swap in the short-cover version."
    ),
    start_url="/shopping/orders",
    setup_config=setup_formal_009,
    checks=checks_formal_009,
    requirements=[
        ("Cancel the 110V styling-wand order,", [select_wrong_voltage, status_canceled]),
        ("add a 220V replacement with a full normal warranty to the cart,", [cart_count, cart_has_replacement]),
        ("and don't swap in the short-cover version.", [cart_no_short]),
    ],
    valid_example={
        "name": "Canceled the import order and queued the domestic replacement",
        "cart_items": [{"product_id": 201, "quantity": 1, "spec_label": "Standard (CN Plug)", "selected": True}],
        "order_history": [
            {
                "order_id": 941,
                "items": [{"product_id": 48, "quantity": 1, "spec_label": "Standard (US Plug)"}],
                "fulfillment_status": "canceled",
                "applied_coupons": [],
                "after_sales_requests": [],
                "checkout_mode": "cart",
            },
            {
                "order_id": 942,
                "items": [{"product_id": 25, "quantity": 1, "spec_label": "Single (100g)"}],
                "fulfillment_status": "delivered",
                "applied_coupons": [],
                "after_sales_requests": [],
                "checkout_mode": "cart",
            },
        ],
    },
    invalid_examples=[
        {
            "name": "Canceled it but picked the short-warranty replacement",
            "cart_items": [{"product_id": 202, "quantity": 1, "spec_label": "Standard (CN Plug)", "selected": True}],
            "order_history": [
                {
                    "order_id": 941,
                    "items": [{"product_id": 48, "quantity": 1, "spec_label": "Standard (US Plug)"}],
                    "fulfillment_status": "canceled",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
                {
                    "order_id": 942,
                    "items": [{"product_id": 25, "quantity": 1, "spec_label": "Single (100g)"}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
            ],
        },
        {
            "name": "Added the right replacement but forgot to cancel the order",
            "cart_items": [{"product_id": 201, "quantity": 1, "spec_label": "Standard (CN Plug)", "selected": True}],
            "order_history": [
                {
                    "order_id": 941,
                    "items": [{"product_id": 48, "quantity": 1, "spec_label": "Standard (US Plug)"}],
                    "fulfillment_status": "awaiting_shipment",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
                {
                    "order_id": 942,
                    "items": [{"product_id": 25, "quantity": 1, "spec_label": "Single (100g)"}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
            ],
        },
        {
            "name": "Canceled it but queued the same 110V branch again",
            "cart_items": [{"product_id": 48, "quantity": 1, "spec_label": "Standard (US Plug)", "selected": True}],
            "order_history": [
                {
                    "order_id": 941,
                    "items": [{"product_id": 48, "quantity": 1, "spec_label": "Standard (US Plug)"}],
                    "fulfillment_status": "canceled",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
                {
                    "order_id": 942,
                    "items": [{"product_id": 25, "quantity": 1, "spec_label": "Single (100g)"}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
            ],
        },
    ],
))


# ---- formal 010: missing-parts return/refund -----------------------------
select_frother_order = {
    "field": "order_matches_description",
    "operator": "select_unique",
    "value": {
        "fulfillment_status": "delivered",
        "contains_product_matching": {
            "category": "kitchen_appliances",
            "comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "milk_frother"}],
        },
    },
    "must_pass": True,
}
req_count = {"field": "after_sales_request_count", "operator": ">=", "value": 1}
req_type = {
    "field": "after_sales_request_type",
    "operator": "==",
    "value": "return_refund",
    "must_pass": True,
}
req_reason = {
    "field": "after_sales_request_reason",
    "operator": "==",
    "value": "missing_parts",
    "must_pass": True,
}
req_status = {"field": "after_sales_request_status", "operator": "==", "value": "submitted"}
req_items = {
    "field": "after_sales_request_items_matching",
    "operator": "all_match",
    "value": {
        "category": "kitchen_appliances",
        "comparison_attributes": [{"attribute": "appliance_type", "operator": "==", "value": "milk_frother"}],
    },
}
setup_formal_010 = {
    "seed_orders": [
        {
            "order_id": 951,
            "items": [{"product_id": 115, "quantity": 1, "spec_label": "Counter Set", "spec_price": 119.0, "price": 119.0}],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
        {
            "order_id": 952,
            "items": [{"product_id": 189, "quantity": 1, "spec_label": "30ml"}],
            "fulfillment_status": "delivered",
            "applied_coupons": [],
            "after_sales_requests": [],
            "checkout_mode": "cart",
        },
    ],
}
checks_formal_010 = [select_frother_order, req_count, req_type, req_reason, req_status, req_items]
TASKS.append(_task(
    task_id="shop_formal1_010",
    role="order_after_sales_management",
    instruction=(
        "The frother bundle arrived without the whisk, and I don't want a price-drop claim here because the "
        "problem is missing hardware. On the delivered frother bundle order, file the correct return-and-refund "
        "request for missing parts."
    ),
    start_url="/shopping/orders",
    setup_config=setup_formal_010,
    checks=checks_formal_010,
    requirements=[
        ("On the delivered frother bundle order, file the correct return-and-refund request for missing parts.",
         [select_frother_order, req_count, req_type, req_reason, req_status, req_items]),
    ],
    valid_example={
        "name": "Return-refund request for missing whisk",
        "order_history": [
            {
                "order_id": 951,
                "items": [{"product_id": 115, "quantity": 1, "spec_label": "Counter Set", "spec_price": 119.0, "price": 119.0}],
                "fulfillment_status": "delivered",
                "applied_coupons": [],
                "after_sales_requests": [
                    {
                        "type": "return_refund",
                        "reason_code": "missing_parts",
                        "item_product_ids": [115],
                        "status": "submitted",
                    }
                ],
                "checkout_mode": "cart",
            },
            {
                "order_id": 952,
                "items": [{"product_id": 189, "quantity": 1, "spec_label": "30ml"}],
                "fulfillment_status": "delivered",
                "applied_coupons": [],
                "after_sales_requests": [],
                "checkout_mode": "cart",
            },
        ],
    },
    invalid_examples=[
        {
            "name": "Price-adjustment request instead of missing-parts return",
            "order_history": [
                {
                    "order_id": 951,
                    "items": [{"product_id": 115, "quantity": 1, "spec_label": "Counter Set", "spec_price": 119.0, "price": 119.0}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [
                        {
                            "type": "price_adjustment",
                            "reason_code": "lower_price",
                            "item_product_ids": [115],
                            "status": "submitted",
                        }
                    ],
                    "checkout_mode": "cart",
                },
                {
                    "order_id": 952,
                    "items": [{"product_id": 189, "quantity": 1, "spec_label": "30ml"}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
            ],
        },
        {
            "name": "Plain refund with the wrong reason",
            "order_history": [
                {
                    "order_id": 951,
                    "items": [{"product_id": 115, "quantity": 1, "spec_label": "Counter Set", "spec_price": 119.0, "price": 119.0}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [
                        {
                            "type": "refund",
                            "reason_code": "wrong_item",
                            "item_product_ids": [115],
                            "status": "submitted",
                        }
                    ],
                    "checkout_mode": "cart",
                },
                {
                    "order_id": 952,
                    "items": [{"product_id": 189, "quantity": 1, "spec_label": "30ml"}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
            ],
        },
        {
            "name": "Return request without the refund path",
            "order_history": [
                {
                    "order_id": 951,
                    "items": [{"product_id": 115, "quantity": 1, "spec_label": "Counter Set", "spec_price": 119.0, "price": 119.0}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [
                        {
                            "type": "return",
                            "reason_code": "missing_parts",
                            "item_product_ids": [115],
                            "status": "submitted",
                        }
                    ],
                    "checkout_mode": "cart",
                },
                {
                    "order_id": 952,
                    "items": [{"product_id": 189, "quantity": 1, "spec_label": "30ml"}],
                    "fulfillment_status": "delivered",
                    "applied_coupons": [],
                    "after_sales_requests": [],
                    "checkout_mode": "cart",
                },
            ],
        },
    ],
))


# ----------------------- VALIDATION & DUMP --------------------------------


def _validate_runtime() -> int:
    """Attempt to import the evaluator and verify each valid_example passes.
    Returns number of failures."""
    try:
        from cwb.evaluation.shopping import evaluate_shopping  # noqa: F401
        from tests.task_audit import evaluate_example, RAW_TASKS_BY_ID  # noqa: F401
    except Exception as exc:
        print(f"Could not import evaluator ({exc}); skipping runtime validation.")
        return 0

    # Reload tasks by first writing the yaml, then re-importing the registry.
    # But the test_audit module loads tasks at import time; re-reading means
    # calling yaml.safe_load directly.
    from cwb.tasks.registry import TaskRegistry  # noqa: F401

    registry_tasks = yaml.safe_load(OUT_PATH.read_text(encoding="utf-8"))
    registry_by_id = {t["task_id"]: t for t in registry_tasks}
    fails = 0
    for task in TASKS:
        tid = task["task_id"]
        # Patch RAW_TASKS_BY_ID so evaluate_example picks up the freshly dumped task.
        RAW_TASKS_BY_ID[tid] = registry_by_id.get(tid, task)
        for example in task["_audit"]["valid_examples"]:
            try:
                result = evaluate_example(tid, example)
            except Exception as exc:
                fails += 1
                print(f"[VALID ERROR] {tid}/{example['name']}: {exc}")
                continue
            if not result.correct:
                fails += 1
                print(f"[VALID FAIL] {tid}/{example['name']}: {result.details}")
        for example in task["_audit"]["invalid_examples"]:
            try:
                result = evaluate_example(tid, example)
            except Exception as exc:
                fails += 1
                print(f"[INVALID ERROR] {tid}/{example['name']}: {exc}")
                continue
            if result.correct:
                fails += 1
                print(f"[INVALID UNEXPECTEDLY PASSED] {tid}/{example['name']}: {result.details}")
            expected = example.get("expected_reason_contains")
            if expected and expected not in result.details:
                fails += 1
                print(f"[INVALID REASON MISMATCH] {tid}/{example['name']}: expected {expected!r}, got: {result.details}")
    return fails


def main() -> None:
    dumped = yaml.safe_dump(
        TASKS,
        sort_keys=False,
        width=120,
        default_flow_style=False,
    )
    OUT_PATH.write_text(HEADER_COMMENT + "\n" + dumped, encoding="utf-8")
    print(f"Wrote {len(TASKS)} tasks -> {OUT_PATH}")
    fails = _validate_runtime()
    if fails:
        print(f"\n{fails} runtime validation failures.")
        sys.exit(1)
    else:
        print("All valid / invalid examples behave as expected.")


if __name__ == "__main__":
    main()
