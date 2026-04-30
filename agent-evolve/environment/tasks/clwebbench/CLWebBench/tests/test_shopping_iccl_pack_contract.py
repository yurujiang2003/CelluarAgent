"""Contract tests for the shopping task pack file."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .task_audit import RAW_TASKS


ICCL_TASKS = [task for task in RAW_TASKS if task["task_id"].startswith("shop_iccl1_")]

ALLOWED_TASK_ROLES = {
    "grounded_selection_purchase",
    "value_optimization_purchase",
    "compatibility_substitute_replenishment",
    "cart_wishlist_checkout_curation",
    "order_lifecycle_management",
    "after_sales_resolution",
}

PRICE_GOALS = {
    "none",
    "budget_cap",
    "min_final_price",
    "min_final_price_under_budget",
}

PROMO_GOALS = {
    "optional",
    "explicit_use_required",
    "implicit_via_min_price",
}

ALLOWED_SETUP_KEYS = {
    "seed_cart",
    "seed_wishlist",
    "seed_followed_shops",
    "seed_member_shops",
    "seed_claimed_coupons",
    "seed_orders",
}


def test_shopping_tasks_live_in_single_yaml_file():
    tasks_dir = Path(__file__).resolve().parents[1] / "data" / "tasks"
    shopping_task_files = sorted(path.name for path in tasks_dir.glob("shopping*_tasks.yaml"))

    assert shopping_task_files == ["shopping_tasks.yaml"]


def test_shopping_pack_contains_only_first_wave_iccl_tasks():
    # IDs must follow shop_iccl1_<NNN> pattern, be unique, and stay within
    # the first-wave numbering envelope. Gaps are allowed so individual tasks
    # can be retired without renumbering the whole suite.
    import re
    task_ids = [task["task_id"] for task in ICCL_TASKS]
    assert task_ids
    assert all(re.fullmatch(r"shop_iccl1_\d{3}", tid) for tid in task_ids)
    assert len(set(task_ids)) == len(task_ids)
    assert task_ids == sorted(task_ids)
    assert not any(task["task_id"].startswith("shop_seq1_") for task in RAW_TASKS)
    assert not any(task["task_id"].startswith("shop_rand1_") for task in RAW_TASKS)


def test_shopping_seed_pack_has_started_reauthoring():
    role_counts = Counter(task["_audit"]["task_role"] for task in ICCL_TASKS)
    module_counts = Counter(task["_audit"]["module"] for task in ICCL_TASKS)

    assert set(role_counts).issubset(ALLOWED_TASK_ROLES)
    assert role_counts == module_counts
    assert role_counts["grounded_selection_purchase"] >= 1


def test_shopping_pack_metadata_shape_is_consistent():
    for raw_task in ICCL_TASKS:
        audit = raw_task["_audit"]
        assert audit["task_role"] in ALLOWED_TASK_ROLES
        assert audit["module"] in ALLOWED_TASK_ROLES
        assert audit["price_goal"] in PRICE_GOALS
        assert audit["promo_goal"] in PROMO_GOALS
        assert len(audit["valid_examples"]) == 1
        assert len(audit["invalid_examples"]) >= 1
        assert raw_task["difficulty"] == "hard"


def test_purchase_tasks_record_candidate_pool_metadata():
    for raw_task in ICCL_TASKS:
        audit = raw_task["_audit"]
        if audit["task_role"] not in {
            "grounded_selection_purchase",
            "value_optimization_purchase",
            "compatibility_substitute_replenishment",
        }:
            continue
        assert audit.get("candidate_pool"), raw_task["task_id"]


def test_shopping_pack_setup_config_uses_only_supported_seed_keys():
    for raw_task in ICCL_TASKS:
        setup_config = raw_task.get("setup_config", {})
        assert set(setup_config).issubset(ALLOWED_SETUP_KEYS), raw_task["task_id"]


def test_shopping_pack_uses_only_neutral_entry_points():
    allowed_exact = {
        "/shopping/",
        "/shopping/deals",
        "/shopping/cart",
        "/shopping/wishlist",
        "/shopping/orders",
    }

    for task in ICCL_TASKS:
        start_url = task["start_url"]
        assert start_url in allowed_exact or start_url.startswith("/shopping/search?"), task["task_id"]


def _iter_predicates(specs):
    for spec in specs:
        if isinstance(spec, dict):
            predicate = spec.get("predicate")
            if predicate is not None:
                yield predicate
            for value in spec.values():
                if isinstance(value, list):
                    yield from _iter_predicates(value)
                elif isinstance(value, dict):
                    yield from _iter_predicates([value])


def test_price_goal_metadata_matches_eval_checks():
    for raw_task in ICCL_TASKS:
        audit = raw_task["_audit"]
        predicates = set(_iter_predicates(raw_task["eval_config"]["checks"]))
        has_budget = "final_price_le" in predicates
        has_cheapest = "order_is_cheapest_satisfying" in predicates
        price_goal = audit["price_goal"]

        if price_goal == "none":
            assert not has_budget, raw_task["task_id"]
            assert not has_cheapest, raw_task["task_id"]
        elif price_goal == "budget_cap":
            assert has_budget, raw_task["task_id"]
            assert not has_cheapest, raw_task["task_id"]
        elif price_goal == "min_final_price":
            assert has_cheapest, raw_task["task_id"]
            assert not has_budget, raw_task["task_id"]
        elif price_goal == "min_final_price_under_budget":
            assert has_budget, raw_task["task_id"]
            assert has_cheapest, raw_task["task_id"]
        else:
            raise AssertionError(f"Unexpected price_goal {price_goal!r} on {raw_task['task_id']}")


def test_promo_goal_metadata_matches_eval_checks():
    for raw_task in ICCL_TASKS:
        audit = raw_task["_audit"]
        predicates = set(_iter_predicates(raw_task["eval_config"]["checks"]))
        has_coupon_optimality = "coupons_fully_applied" in predicates
        promo_goal = audit["promo_goal"]

        if promo_goal == "optional":
            assert not has_coupon_optimality, raw_task["task_id"]
        elif promo_goal == "explicit_use_required":
            assert has_coupon_optimality, raw_task["task_id"]
        elif promo_goal == "implicit_via_min_price":
            assert not has_coupon_optimality, raw_task["task_id"]
        else:
            raise AssertionError(f"Unexpected promo_goal {promo_goal!r} on {raw_task['task_id']}")
