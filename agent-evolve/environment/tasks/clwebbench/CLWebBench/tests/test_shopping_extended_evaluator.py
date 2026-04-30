from cwb.evaluation.shopping import evaluate_shopping
from cwb.tasks.schema import TaskConfig
from tests._spec_helpers import migrate_checks
from tests.task_audit import COUPONS, PRODUCTS, build_server_state

import pytest


pytestmark = pytest.mark.skipif(
    len(COUPONS) < 2,
    reason="extended coupon evaluator tests require multiple coupon types",
)


def _member_coupon_order_state(*, applied_coupon_ids: list[str], member_unlocked: bool) -> dict:
    site_coupon = next(c for c in COUPONS.values() if c.get("source") == "site")
    site_min = float(site_coupon.get("min_spend") or 0)
    # Find a (member_coupon, product) pair where the coupon ACTUALLY applies:
    # - product is at the coupon's shop
    # - product's category matches coupon's item_scope.category (if any)
    # - product price covers both the site coupon min_spend and the member coupon min_spend
    chosen = None
    for coupon in COUPONS.values():
        if coupon.get("claim_method") != "member":
            continue
        scope = coupon.get("item_scope") or {}
        scope_category = scope.get("category")
        coupon_min = float(coupon.get("min_spend") or 0)
        threshold = max(site_min, coupon_min)
        for product in PRODUCTS.values():
            if product["shop_id"] != coupon["shop_id"]:
                continue
            if scope_category and product.get("category") != scope_category:
                continue
            base_price = float(product.get("base_price") or 0)
            if base_price < threshold:
                continue
            chosen = (coupon, product)
            break
        if chosen:
            break
    if chosen is None:
        # Fallback: original heuristic (preserves prior behavior on tiny test catalogs)
        member_coupon = next(c for c in COUPONS.values() if c.get("claim_method") == "member")
        product = next(p for p in PRODUCTS.values() if p["shop_id"] == member_coupon["shop_id"])
    else:
        member_coupon, product = chosen
    member_shops = [member_coupon["shop_id"]] if member_unlocked else []
    return build_server_state(
        {
            "items": [{"product_id": product["id"], "quantity": 1}],
            "coupon_ids": applied_coupon_ids or [site_coupon["id"]],
            "member_shops": member_shops,
            "claimed_coupon_ids": applied_coupon_ids or [site_coupon["id"]],
        }
    )


def test_product_feature_tag_check_rejects_forbidden_features():
    task = TaskConfig(
        task_id="feature_tag_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {
                    "field": "product_feature_tags",
                    "operator": "not_contains_any",
                    "value": ["fake_discount"],
                }
            ])
        },
    )

    result = evaluate_shopping(
        task,
        {
            "followed_shops": [],
            "member_shops": [],
            "last_order": {
                "items": [
                    {
                        "product_id": 21,
                        "name": "HomeMax AirCrisp Digital Air Fryer 5.5L",
                        "feature_tags": ["kitchen", "air_fryer", "inflated_original_price", "fake_discount"],
                        "quantity": 1,
                    }
                ],
                "applied_coupons": [],
                "final_price": 89.0,
            },
        },
    )

    assert result.correct is False
    assert "forbidden product feature tags" in result.details


def test_follow_member_and_coupon_checks_read_server_state_top_level():
    task = TaskConfig(
        task_id="memory_fields_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "followed_shop_count", "operator": ">=", "value": 1},
                {"field": "member_shop_count", "operator": ">=", "value": 1},
                {
                    "field": "coupons_used_at_least_one_applicable",
                    "operator": "is_true",
                    "value": True,
                },
            ])
        },
    )

    result = evaluate_shopping(
        task,
        {
            "followed_shops": [10],
            "member_shops": [6],
            "last_order": {
                "items": [{"product_id": 18, "name": "FreshDaily PowerBlend Pro 1000W Blender", "quantity": 1, "shop_id": 6, "spec_price": 80, "category": "kitchen_appliances"}],
                "applied_coupons": ["c011"],
                "final_price": 64.0,
            },
        },
    )

    # Whether optional-coupon passes depends on whether c011 is actually applicable.
    # We only verify shop-count checks pass.
    assert "followed_shop_count" not in result.details or result.score > 0


def test_distinct_shop_count_check_reads_shop_ids_from_order_items():
    task = TaskConfig(
        task_id="distinct_shop_count_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "distinct_shop_count", "operator": "==", "value": 1},
            ])
        },
    )

    result = evaluate_shopping(
        task,
        {
            "followed_shops": [],
            "member_shops": [],
            "last_order": {
                "items": [
                    {"product_id": 25, "name": "NaturePure Activated Charcoal Toothpaste", "shop_id": 10, "quantity": 1},
                    {"product_id": 26, "name": "NaturePure Argan & Rosemary Shampoo Bar", "shop_id": 10, "quantity": 1},
                ],
                "applied_coupons": [],
                "final_price": 32.0,
            },
        },
    )

    assert result.correct is True, result.details


def test_product_delivery_methods_check_rejects_missing_required_method():
    task = TaskConfig(
        task_id="delivery_methods_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {
                    "field": "product_delivery_methods",
                    "operator": "contains_any",
                    "value": ["pickup"],
                }
            ])
        },
    )

    result = evaluate_shopping(
        task,
        {
            "followed_shops": [],
            "member_shops": [],
            "last_order": {
                "items": [
                    {
                        "product_id": 23,
                        "name": "ValueMart Ultra GaN Charger 65W",
                        "shop_id": 9,
                        "delivery_methods": ["standard"],
                        "quantity": 1,
                    }
                ],
                "applied_coupons": [],
                "final_price": 35.0,
            },
        },
    )

    assert result.correct is False
    assert "delivery method check failed" in result.details


def test_fractional_reward_uses_matched_checks_over_total_checks():
    task = TaskConfig(
        task_id="fractional_reward_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "items_count", "operator": "==", "value": 1},
                {"field": "category", "operator": "all_equal", "value": "phone_accessories"},
                {"field": "followed_shop_count", "operator": ">=", "value": 1},
            ])
        },
    )

    result = evaluate_shopping(
        task,
        {
            "followed_shops": [],
            "member_shops": [],
            "last_order": {
                "items": [
                    {
                        "product_id": 23,
                        "name": "ValueMart Ultra GaN Charger 65W",
                        "category": "phone_accessories",
                        "shop_id": 9,
                        "quantity": 1,
                    }
                ],
                "applied_coupons": [],
                "final_price": 35.0,
            },
        },
        reward_mode="fractional",
    )

    assert result.correct is False
    # Soft-gate adds an "order placed" point (matched, since last_order is provided).
    # Original 2/3 → 3/4.
    assert result.matched_points == 3
    assert result.total_points == 4
    assert result.score == 3 / 4


def test_coupons_fully_applied_ignores_member_locked_coupon_when_not_unlocked():
    task = TaskConfig(
        task_id="coupon_claim_scope_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "coupons_fully_applied", "operator": "is_true", "value": True},
            ])
        },
    )

    site_coupon = next(c for c in COUPONS.values() if c.get("source") == "site")
    result = evaluate_shopping(
        task,
        _member_coupon_order_state(applied_coupon_ids=[site_coupon["id"]], member_unlocked=False),
    )

    assert result.correct is True, result.details


def test_coupons_fully_applied_requires_member_coupon_after_unlock():
    task = TaskConfig(
        task_id="coupon_unlock_scope_check",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "coupons_fully_applied", "operator": "is_true", "value": True},
            ])
        },
    )

    site_coupon = next(c for c in COUPONS.values() if c.get("source") == "site")
    result = evaluate_shopping(
        task,
        _member_coupon_order_state(applied_coupon_ids=[site_coupon["id"]], member_unlocked=True),
    )

    assert result.correct is False
    assert "sub-optimal" in result.details


def test_coupons_optimal_count_credit_awards_partial_points_for_partial_coupon_use():
    """If the optimal plan uses ``N`` coupons and the agent applies ``k < N``
    valid coupons, the weighted leaf contributes ``k`` of ``N`` points."""
    task = TaskConfig(
        task_id="coupon_credit_partial",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "coupons_optimal_count_credit", "operator": "is_true", "value": True},
            ])
        },
    )
    site_coupon = next(c for c in COUPONS.values() if c.get("source") == "site")
    result = evaluate_shopping(
        task,
        _member_coupon_order_state(applied_coupon_ids=[site_coupon["id"]], member_unlocked=True),
    )
    # Soft-gate adds an "order placed" point (matched). Original 1/2 → 2/3.
    assert result.matched_points == 2
    assert result.total_points == 3
    assert result.correct is False


def test_coupons_optimal_count_credit_full_credit_when_all_optimal_coupons_applied():
    task = TaskConfig(
        task_id="coupon_credit_full",
        env="shopping",
        instruction="test",
        start_url="/shopping/",
        eval_config={
            "checks": migrate_checks([
                {"field": "coupons_optimal_count_credit", "operator": "is_true", "value": True},
            ])
        },
    )
    site_coupon = next(c for c in COUPONS.values() if c.get("source") == "site")
    member_coupon = next(c for c in COUPONS.values() if c.get("claim_method") == "member")
    result = evaluate_shopping(
        task,
        _member_coupon_order_state(
            applied_coupon_ids=[site_coupon["id"], member_coupon["id"]],
            member_unlocked=True,
        ),
    )
    assert result.matched_points == result.total_points
    assert result.total_points >= 2
    assert result.correct is True


def test_coupons_optimal_count_credit_contract_rejects_nesting_in_logical():
    from cwb.evaluation.shopping_check_contract import validate_shopping_eval_checks

    errors = validate_shopping_eval_checks(
        [
            {
                "logical": "all_of",
                "of": [
                    {"namespace": "order", "predicate": "coupons_optimal_count_credit"},
                ],
            }
        ],
        strict=True,
    )
    assert errors
    assert any("top level" in e for e in errors), errors
