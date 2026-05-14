"""Guardrails for the shopping spec-only cutover."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from cwb.evaluation.shopping import evaluate_shopping
from cwb.evaluation.shopping_check_contract import validate_shopping_eval_checks
from cwb.evaluation.shopping_spec import parse_check_list
from cwb.tasks.schema import TaskConfig


ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "data" / "tasks" / "shopping_tasks.yaml"
COUPONS_PATH = ROOT / "data" / "shopping" / "coupons.json"


def test_shopping_task_yaml_is_pure_spec_and_validates_in_strict_mode():
    raw_tasks = yaml.safe_load(TASKS_PATH.read_text(encoding="utf-8"))
    for raw_task in raw_tasks:
        checks = raw_task.get("eval_config", {}).get("checks", [])
        assert validate_shopping_eval_checks(checks, strict=True) == [], raw_task["task_id"]
        parse_check_list(checks, strict=True)
        assert not any("field" in check or "operator" in check for check in checks), raw_task["task_id"]


def test_runtime_evaluator_rejects_legacy_check_dicts():
    task = TaskConfig(
        task_id="legacy_runtime_smoke",
        env="shopping",
        instruction="legacy residue smoke",
        start_url="/shopping/",
        eval_config={
            "checks": [
                {"field": "items_count", "operator": "==", "value": 1},
            ],
        },
    )

    result = evaluate_shopping(
        task,
        {
            "cart": [],
            "wishlist": [],
            "order_history": [],
            "claimed_coupons": [],
            "followed_shops": [],
            "member_shops": [],
            "last_order": {
                "items": [{"product_id": 1, "quantity": 1, "shop_id": 1, "category": "wireless_earbuds"}],
                "final_price": 1.0,
                "applied_coupons": [],
            },
        },
    )

    assert result.correct is False
    assert "legacy check dict" in result.details


def test_legacy_bridge_is_available_only_when_explicitly_requested():
    legacy_checks = [{"field": "items_count", "operator": "==", "value": 1}]

    strict_errors = validate_shopping_eval_checks(legacy_checks, strict=True)
    permissive_errors = validate_shopping_eval_checks(legacy_checks, strict=False)

    assert strict_errors
    assert permissive_errors == []


# Coupons whose ``applicable_product_ids`` list was grandfathered in before the
# property-scope migration. Any *new* coupon must express its scope via
# ``item_scope`` (property description dict) so adding a new SKU that fits the
# semantics automatically makes the coupon apply. Empty today — c004 was
# migrated off product-id whitelisting.
ALLOWED_PRODUCT_ID_WHITELIST_COUPONS: set[str] = set()


def test_coupons_scope_is_property_based_not_id_whitelisted():
    """Regression guard: no coupon smuggles property semantics through
    ``applicable_product_ids``.

    Exceptions must be listed in :data:`ALLOWED_PRODUCT_ID_WHITELIST_COUPONS`
    with a comment explaining why a pure property description cannot work.
    Adding a new coupon that hard-codes product ids without an entry here
    fails this test, forcing the author to use ``item_scope`` instead.
    """
    coupons = json.loads(COUPONS_PATH.read_text(encoding="utf-8"))
    offenders = [
        c["id"]
        for c in coupons
        if c.get("applicable_product_ids") is not None
        and c["id"] not in ALLOWED_PRODUCT_ID_WHITELIST_COUPONS
    ]
    assert offenders == [], (
        "Coupons must scope by property (item_scope) rather than a product-id "
        f"whitelist. Offenders: {offenders}. Migrate them to item_scope (see "
        "c004 for a reference) or add them to ALLOWED_PRODUCT_ID_WHITELIST_COUPONS "
        "with a justifying comment."
    )


def test_item_scope_uses_known_property_vocabulary():
    """Coupons authored with ``item_scope`` must parse as a valid product
    description (same vocabulary as task-eval descriptions)."""
    from cwb.evaluation.shopping_properties import item_satisfies

    coupons = json.loads(COUPONS_PATH.read_text(encoding="utf-8"))
    probe_item = {
        "product_id": -1,
        "shop_id": -1,
        "category": "__probe__",
        "feature_tags": [],
        "condition": "new",
        "specs": [{"label": "probe", "price": 0}],
        "spec_label": "probe",
        "spec_price": 0,
        "quantity": 1,
    }
    for coupon in coupons:
        scope = coupon.get("item_scope")
        if scope is None:
            continue
        assert isinstance(scope, dict), f"{coupon['id']}: item_scope must be a dict"
        item_satisfies(probe_item, scope)
