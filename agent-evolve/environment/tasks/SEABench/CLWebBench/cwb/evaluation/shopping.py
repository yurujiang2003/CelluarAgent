"""Evaluation logic for shopping tasks.

The evaluator operates on ``PropertySpec`` / ``LogicalSpec`` trees parsed
from ``task.eval_config.checks``. Each top-level spec contributes one
point; ``must_pass`` on any failing top-level spec trips the gate and
caps fractional credit at 0.5.

Internally, the predicate implementations (``_check_*``) still take the
legacy ``(field, operator, value)`` triple -- :class:`PropertySpec` leaves
are translated to that shape by
:func:`cwb.evaluation.shopping_spec.property_spec_to_legacy_check` so the
evaluator machinery stays bit-identical with earlier snapshots.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

from cwb.evaluation.shopping_check_contract import validate_shopping_eval_checks
from cwb.evaluation import shopping_properties as props
from cwb.evaluation.shopping_spec import (
    LogicalSpec,
    PropertySpec,
    iter_leaves,
    parse_check_list,
    property_spec_to_legacy_check,
)
from cwb.tasks.schema import TaskConfig


SHOP_LEVEL_FIELDS = {
    "shop_profile_tags",
    "shop_rating",
    "shop_rating_count",
    "shop_verified",
    "shop_fulfillment_rate",
    "shop_negative_review_rate",
    "shop_active_listing_count",
}

ORDER_LEVEL_FIELDS = {
    "product_comparison_attributes",
    "product_compatibility_tags",
    "order_contains_product_matching",
    "order_contains_no_product_matching",
    "coupons_fully_applied",
    "coupons_used_at_least_one_applicable",
    "coupons_not_used",
    "order_is_cheapest_satisfying",
}

STATE_COLLECTION_FIELDS = {
    "followed_shop_count",
    "member_shop_count",
}

CART_FIELDS = {
    "cart_items_count",
    "cart_selected_items_count",
    "cart_contains_product_matching",
    "cart_contains_no_product_matching",
    "cart_selected_contains_product_matching",
    "cart_selected_contains_no_product_matching",
}

WISHLIST_FIELDS = {
    "wishlist_items_count",
    "wishlist_contains_product_matching",
    "wishlist_contains_no_product_matching",
}

ORDER_HISTORY_STATE_FIELDS = {
    "order_history_count",
    "last_order_checkout_mode",
    "order_matches_description",
}

AFTER_SALES_FIELDS = {
    "target_order_fulfillment_status",
    "after_sales_request_count",
    "after_sales_request_type",
    "after_sales_request_reason",
    "after_sales_request_items_matching",
    "after_sales_request_status",
}

# Order-namespace predicates that fundamentally require placed-order metadata
# (final_price, applied_coupons, etc.) and cannot meaningfully fall back to
# cart items. When ``last_order is None`` these fail individually.
NEEDS_ORDER_METADATA_FIELDS = {
    "final_price",
    "coupons_fully_applied",
    "coupons_used_at_least_one_applicable",
    "coupons_not_used",
    "order_is_cheapest_satisfying",
}


# Set of top-level spec categories by namespace. Purchase-level specs live in
# namespace 'order'; state-level specs in 'state'; after-sales in 'after_sales'.
def _top_level_namespace(spec) -> str:
    """Determine the top-level namespace for a spec node.

    For leaves the spec namespace is returned directly. For ``LogicalSpec``
    trees we require every leaf to share the same namespace so that scoring
    and dispatch stay unambiguous; any violation raises ``ValueError`` which
    :func:`evaluate_shopping` surfaces as a contract error.
    """
    leaves = list(iter_leaves(spec))
    if not leaves:
        raise ValueError("empty spec tree")
    namespaces = {leaf.namespace for leaf in leaves}
    if len(namespaces) > 1:
        raise ValueError(
            f"LogicalSpec mixes namespaces: {sorted(namespaces)} (each top-level "
            "spec must be fully within order/state/after_sales)"
        )
    return next(iter(namespaces))


@dataclass
class EvalResult:
    """Outcome of evaluating a single task attempt.

    Attributes:
        correct: Whether the task was completed correctly.
        terminal: Whether the task has reached a terminal state.
        score: Numeric score in [0.0, 1.0].
        details: Human-readable explanation of the result.
    """

    correct: bool
    terminal: bool
    score: float
    details: str = ""
    matched_points: int = 0
    total_points: int = 0


def compute_reward_score(reward_mode: str, matched_points: int, total_points: int, correct: bool) -> float:
    if reward_mode == "binary":
        return 1.0 if correct else 0.0
    if reward_mode == "fractional":
        if total_points <= 0:
            return 0.0
        return matched_points / total_points
    raise ValueError(f"Unsupported reward_mode={reward_mode!r}")


def _result(
    *,
    reward_mode: str,
    matched_points: int,
    total_points: int,
    correct: bool,
    terminal: bool,
    details: str,
    score_cap: float | None = None,
) -> EvalResult:
    score = compute_reward_score(reward_mode, matched_points, total_points, correct)
    if score_cap is not None:
        score = min(score, score_cap)
    return EvalResult(
        correct=correct,
        terminal=terminal,
        score=score,
        details=details,
        matched_points=matched_points,
        total_points=total_points,
    )


def evaluate_shopping(
    task: TaskConfig,
    server_state: dict,
    reward_mode: str = "binary",
) -> EvalResult:
    """Evaluate a shopping task against the server-side state.

    Args:
        task: The task definition (contains eval_config.checks in canonical
            PropertySpec / LogicalSpec form).
        server_state: Dict from GET /api/shopping/state.

    Returns:
        EvalResult indicating pass/fail and reason.
    """
    checks = task.eval_config.get("checks", [])
    spec_errors = validate_shopping_eval_checks(checks)
    if spec_errors:
        return _result(
            reward_mode=reward_mode,
            matched_points=0,
            total_points=len(checks),
            correct=False,
            terminal=True,
            details="Invalid eval_config.checks: " + "; ".join(spec_errors),
        )

    specs = parse_check_list(checks, strict=True)

    # Partition top-level specs by namespace. Each top-level node contributes
    # 1 point regardless of whether it's a leaf or a logical composite.
    purchase_specs: list = []
    state_specs: list = []
    after_sales_specs: list = []
    for spec in specs:
        try:
            ns = _top_level_namespace(spec)
        except ValueError as exc:
            return _result(
                reward_mode=reward_mode,
                matched_points=0,
                total_points=len(checks),
                correct=False,
                terminal=True,
                details=f"Invalid eval_config.checks: {exc}",
            )
        if ns == "order":
            purchase_specs.append(spec)
        elif ns == "state":
            state_specs.append(spec)
        elif ns == "after_sales":
            after_sales_specs.append(spec)
        else:
            return _result(
                reward_mode=reward_mode,
                matched_points=0,
                total_points=len(checks),
                correct=False,
                terminal=True,
                details=f"Invalid eval_config.checks: unknown namespace {ns}",
        )

    last_order = server_state.get("last_order")
    total_points = len(specs)
    matched_points = 0
    failed_must_pass = False

    # Soft-gate: instead of short-circuiting to 0/N when no order has been placed,
    # we treat "order placed" as an additional evaluation point (added below) and
    # let each order-namespace leaf either fail individually or fall back to the
    # agent's cart for partial credit on item-level checks.
    #   * ``last_order`` present -> evaluate against the placed order's items
    #     (existing behaviour).
    #   * ``last_order`` is None  -> use the agent's *selected* cart items as
    #     a proxy. Item-level predicates (product match, count, category, etc.)
    #     can still earn credit; metadata predicates (final_price, coupons)
    #     fail individually via the per-leaf guard further down.
    if purchase_specs and last_order is not None:
        last_order = {
            **last_order,
            "followed_shops": list(server_state.get("followed_shops", [])),
            "member_shops": list(server_state.get("member_shops", [])),
            "claimed_coupons": list(server_state.get("claimed_coupons", [])),
        }
        items = last_order.get("items", [])
        if not items:
            return _result(
                reward_mode=reward_mode,
                matched_points=matched_points,
                total_points=total_points,
                correct=False,
                terminal=False,
                details="Order is empty",
            )
    elif purchase_specs:
        cart_items = server_state.get("cart", []) or []
        items = [it for it in cart_items if it.get("selected", True)]
    else:
        items = []

    # Check if any purchase leaf references shop-level metrics or a shop-aware
    # description. If so we must load the shop snapshot and attach it to items.
    purchase_leaves = [leaf for spec in purchase_specs for leaf in iter_leaves(spec)]
    ordered_shops = None
    ordered_shops_error = ""
    needs_shops = any(
        _leaf_references_shop(leaf) for leaf in purchase_leaves
    )
    if needs_shops:
        try:
            ordered_shops = _resolve_ordered_shops(task.variant, items)
        except ValueError as exc:
            ordered_shops_error = str(exc)

    if purchase_specs and not ordered_shops_error:
        try:
            shop_map = _load_shop_snapshot(task.variant)
        except ValueError as exc:
            ordered_shops_error = str(exc)
        else:
            items = props.attach_shops(items, shop_map)
            if last_order is not None:
                last_order = {**last_order, "items": items}

    try:
        all_coupons = _load_coupon_snapshot(task.variant)
    except Exception:
        all_coupons = []
    try:
        all_shops_map = _load_shop_snapshot(task.variant)
    except Exception:
        all_shops_map = {}

    target_order = None
    target_order_error = ""
    state_leaves = [leaf for spec in state_specs for leaf in iter_leaves(spec)]
    has_order_selector = any(
        leaf.predicate == "order_matches_description" for leaf in state_leaves
    )
    if after_sales_specs or has_order_selector:
        target_order, target_order_error = _resolve_target_order(
            state_leaves, server_state, variant=task.variant,
        )

    first_failure = ordered_shops_error or target_order_error
    failure_messages: list[str] = []

    def _note_failure(message: str) -> None:
        nonlocal first_failure
        if not message:
            return
        if message not in failure_messages:
            failure_messages.append(message)
        if not first_failure:
            first_failure = message

    def _run_leaf(leaf: PropertySpec) -> tuple[int, int, str]:
        """Return (matched_points, total_points, msg) for one leaf.

        Almost every predicate contributes 1 point (passed -> (1,1)), except
        weighted predicates like ``coupons_optimal_count_credit`` which spread
        fractional credit across the number of coupons in the optimal plan.
        """
        legacy = property_spec_to_legacy_check(leaf)
        ns = leaf.namespace
        if ns == "order":
            # Soft-gate cart fallback: when no order has been placed, only the
            # checks that need real placed-order metadata (final_price, coupons,
            # etc.) hard-fail. Item-level checks fall through and evaluate
            # against ``items`` which has been seeded with the agent's selected
            # cart items above.
            if last_order is None and legacy.get("field") in NEEDS_ORDER_METADATA_FIELDS:
                return 0, 1, "Order not placed"
            if leaf.predicate == "coupons_optimal_count_credit":
                return _check_coupons_optimal_count_credit(
                    items=items,
                    order=last_order or {},
                    all_coupons=all_coupons,
                    shop_map=all_shops_map,
                    server_state=server_state,
                )
            if legacy.get("field") in SHOP_LEVEL_FIELDS and ordered_shops_error:
                return 0, 1, ordered_shops_error
            passed, msg = _run_check(
                legacy,
                items,
                last_order,
                ordered_shops,
                server_state,
                all_coupons=all_coupons,
                all_shops_map=all_shops_map,
            )
            return (1 if passed else 0), 1, msg
        if ns == "state":
            if leaf.predicate == "order_matches_description":
                passed = target_order is not None
                return (1 if passed else 0), 1, ("" if passed else target_order_error)
            passed, msg = _run_state_check(legacy, server_state, task.variant)
            return (1 if passed else 0), 1, msg
        if ns == "after_sales":
            if after_sales_specs and target_order is None:
                return 0, 1, target_order_error or "No target order available"
            passed, msg = _run_after_sales_check(legacy, target_order)
            return (1 if passed else 0), 1, msg
        return 0, 1, f"Unknown namespace: {ns}"

    def _eval_spec(spec) -> tuple[int, int, str]:
        if isinstance(spec, PropertySpec):
            return _run_leaf(spec)
        assert isinstance(spec, LogicalSpec)
        # Logical composites always score as a single binary gate (1 point),
        # regardless of how their children are weighted. Weighted predicates
        # are enforced to be top-level by the contract validator.
        child_results = [_eval_spec(child) for child in spec.of]
        passes = [m == t and t > 0 for m, t, _ in child_results]
        if spec.logical == "all_of":
            ok = all(passes)
            if ok:
                return 1, 1, ""
            msgs = [msg for (p, (_m, _t, msg)) in zip(passes, child_results) if not p and msg]
            return 0, 1, ("all_of: " + " & ".join(msgs) if msgs else "all_of failed")
        if spec.logical == "any_of":
            ok = any(passes)
            if ok:
                return 1, 1, ""
            msgs = [msg for (_m, _t, msg) in child_results if msg]
            return 0, 1, ("any_of: " + " | ".join(msgs) if msgs else "any_of: none matched")
        # none_of
        ok = not any(passes)
        if ok:
            return 1, 1, ""
        hits = [
            (child.description or "child")
            for child, p in zip(spec.of, passes)
            if p
        ]
        return 0, 1, f"none_of: unexpectedly matched {hits}"

    # Reset total_points: each spec contributes a variable number of points now.
    total_points = 0
    for spec_group in (state_specs, purchase_specs, after_sales_specs):
        for spec in spec_group:
            m, t, msg = _eval_spec(spec)
            matched_points += m
            total_points += t
            if m < t:
                failed_must_pass = failed_must_pass or spec.must_pass
            _note_failure(msg)

    # Soft-gate: tasks with purchase_specs accrue an extra "order placed" point.
    # This avoids 0/N from a single missing checkout and lets agents earn partial
    # credit on independent state / after-sales checks while still being penalised
    # on the order step itself.
    if purchase_specs:
        total_points += 1
        if last_order is not None:
            matched_points += 1
        else:
            _note_failure("Order not placed (checkout point)")

    if ordered_shops_error:
        return _result(
            reward_mode=reward_mode,
            matched_points=matched_points,
            total_points=total_points,
            correct=False,
            terminal=True,
            details=ordered_shops_error,
        )

    if target_order is None and after_sales_specs:
        return _result(
            reward_mode=reward_mode,
            matched_points=matched_points,
            total_points=total_points,
            correct=False,
            terminal=True,
            details=target_order_error,
        )

    if matched_points < total_points:
        score_cap = 0.5 if reward_mode == "fractional" and failed_must_pass else None
        combined = " | ".join(failure_messages) if failure_messages else (
            first_failure or "Some checks failed"
        )
        if failed_must_pass:
            combined = f"{combined} | Must-pass gate failed"
        return _result(
            reward_mode=reward_mode,
            matched_points=matched_points,
            total_points=total_points,
            correct=False,
            terminal=False,
            details=combined,
            score_cap=score_cap,
        )

    return _result(
        reward_mode=reward_mode,
        matched_points=matched_points,
        total_points=total_points,
        correct=True,
        terminal=False,
        details="All checks passed",
    )


def _leaf_references_shop(leaf: PropertySpec) -> bool:
    """Return True when a leaf needs shop metadata to be evaluated.

    This covers direct shop-level metric predicates and property
    descriptions that filter on ``shop_*`` slots.
    """
    legacy = property_spec_to_legacy_check(leaf)
    if legacy.get("field") in SHOP_LEVEL_FIELDS:
        return True
    if legacy.get("field") in {
        "order_contains_product_matching",
        "order_contains_no_product_matching",
    }:
        value = legacy.get("value")
        if isinstance(value, dict):
            return any(
                k.startswith("shop_profile_tags_")
                or k in {"shop_rating_gte", "shop_verified", "shop_fulfillment_rate_gte"}
                for k in value.keys()
            )
    return False


def _run_check(
    check: dict,
    items: list[dict],
    order: dict,
    ordered_shops: list[dict] | None,
    server_state: dict,
    *,
    all_coupons: list[dict] | None = None,
    all_shops_map: dict[int, dict] | None = None,
) -> tuple[bool, str]:
    """Run a single check against the order.

    Returns:
        (passed, message) tuple.
    """
    op = check["operator"]
    value = check["value"]
    field = check["field"]

    if field == "items_count":
        return _check_count(op, value, items)
    if field == "category":
        return _check_category(op, value, items)
    if field == "distinct_shop_count":
        return _check_distinct_shop_count(op, value, items)
    if field == "total_price":
        return _check_total_price(op, value, items)
    if field == "final_price":
        return _check_final_price(op, value, order)
    if field == "condition":
        return _check_condition(op, value, items)
    if field == "product_feature_tags":
        return _check_product_feature_tags(op, value, items)
    if field == "product_delivery_methods":
        return _check_product_delivery_methods(op, value, items)
    if field == "shipping_days":
        return _check_shipping_days(op, value, items)
    if field == "shop_profile_tags":
        return _check_shop_profile_tags(op, value, ordered_shops or [])
    if field == "shop_rating":
        return _check_shop_metric(op, value, ordered_shops or [], "rating", "rating")
    if field == "shop_rating_count":
        return _check_shop_metric(op, value, ordered_shops or [], "rating_count", "rating_count")
    if field == "shop_verified":
        return _check_shop_metric(op, value, ordered_shops or [], "verified", "verified")
    if field == "shop_fulfillment_rate":
        return _check_shop_metric(
            op,
            value,
            ordered_shops or [],
            "fulfillment_rate",
            "fulfillment_rate",
        )
    if field == "shop_negative_review_rate":
        return _check_shop_metric(
            op,
            value,
            ordered_shops or [],
            "negative_review_rate",
            "negative_review_rate",
        )
    if field == "shop_active_listing_count":
        return _check_shop_metric(
            op,
            value,
            ordered_shops or [],
            "active_listing_count",
            "active_listing_count",
        )
    if field == "product_comparison_attributes":
        return _check_product_comparison_attributes(op, value, items)
    if field == "product_compatibility_tags":
        return _check_product_compatibility_tags(op, value, items)

    if field == "order_contains_product_matching":
        return _check_order_contains_matching(op, value, items)
    if field == "order_contains_no_product_matching":
        return _check_order_contains_no_matching(op, value, items)

    if field == "coupons_fully_applied":
        return _check_coupons_fully_applied(
            op,
            value,
            items,
            order,
            all_coupons,
            all_shops_map,
            server_state,
        )
    if field == "coupons_used_at_least_one_applicable":
        return _check_coupons_at_least_one(op, value, items, order, all_coupons)
    if field == "coupons_not_used":
        return _check_coupons_not_used(op, value, order)
    if field == "order_is_cheapest_satisfying":
        return _check_order_is_cheapest(op, value, items, order, all_shops_map, all_coupons, server_state)

    return False, f"Unknown shopping check field: {field}"


def _run_state_check(
    check: dict,
    server_state: dict,
    variant: str = "default",
) -> tuple[bool, str]:
    field = check["field"]
    op = check["operator"]
    value = check["value"]

    try:
        shop_map = _load_shop_snapshot(variant)
    except Exception:
        shop_map = {}

    if field == "followed_shop_count":
        return _check_state_count(
            op,
            value,
            len(server_state.get("followed_shops", [])),
            "Followed shop count",
        )
    if field == "member_shop_count":
        return _check_state_count(
            op,
            value,
            len(server_state.get("member_shops", [])),
            "Member shop count",
        )
    if field == "order_history_count":
        return _check_state_count(
            op,
            value,
            len(server_state.get("order_history", [])),
            "Order history count",
        )
    if field == "last_order_checkout_mode":
        order = server_state.get("last_order")
        if order is None:
            return False, "No order placed yet"
        actual = order.get("checkout_mode")
        if op == "==" and actual != value:
            return False, f"Checkout mode mismatch: expected {value}, got {actual}"
        return True, ""
    if field == "cart_items_count":
        return _check_state_count(
            op,
            value,
            len(server_state.get("cart", [])),
            "Cart item count",
        )
    if field == "cart_selected_items_count":
        selected_count = sum(
            1 for item in server_state.get("cart", [])
            if item.get("selected", True)
        )
        return _check_state_count(op, value, selected_count, "Selected cart item count")
    if field == "wishlist_items_count":
        return _check_state_count(
            op,
            value,
            len(server_state.get("wishlist", [])),
            "Wishlist item count",
        )

    cart_items = props.attach_shops(list(server_state.get("cart", [])), shop_map)
    wishlist_entries = _wishlist_as_items(server_state.get("wishlist", []), shop_map)

    if field == "cart_contains_product_matching":
        if op != "exists":
            return False, f"Unsupported {field} operator: {op!r}"
        return _check_exists_matching(value, cart_items, "cart")
    if field == "cart_contains_no_product_matching":
        if op != "none":
            return False, f"Unsupported {field} operator: {op!r}"
        return _check_none_matching(value, cart_items, "cart")
    if field == "cart_selected_contains_product_matching":
        if op != "exists":
            return False, f"Unsupported {field} operator: {op!r}"
        selected_items = [c for c in cart_items if c.get("selected", True)]
        return _check_exists_matching(value, selected_items, "selected cart")
    if field == "cart_selected_contains_no_product_matching":
        if op != "none":
            return False, f"Unsupported {field} operator: {op!r}"
        selected_items = [c for c in cart_items if c.get("selected", True)]
        return _check_none_matching(value, selected_items, "selected cart")
    if field == "wishlist_contains_product_matching":
        if op != "exists":
            return False, f"Unsupported {field} operator: {op!r}"
        return _check_exists_matching(value, wishlist_entries, "wishlist")
    if field == "wishlist_contains_no_product_matching":
        if op != "none":
            return False, f"Unsupported {field} operator: {op!r}"
        return _check_none_matching(value, wishlist_entries, "wishlist")

    return False, f"Unknown shopping state check field: {field}"


def _wishlist_as_items(wishlist: list[dict], shop_map: dict[int, dict]) -> list[dict]:
    try:
        product_map = _load_product_snapshot("default")
    except Exception:
        product_map = {}

    items = []
    for entry in wishlist:
        pid = entry.get("product_id")
        product = product_map.get(pid, {})
        item = {
            "product_id": pid,
            "name": entry.get("product_name", product.get("name", "")),
            "category": product.get("category", entry.get("category", "")),
            "feature_tags": list(product.get("feature_tags", [])),
            "delivery_methods": [],
            "comparison_attributes": dict(product.get("comparison_attributes", {})),
            "compatibility_tags": list(product.get("compatibility_tags", [])),
            "condition": product.get("condition", "new"),
            "shipping_days": product.get("shipping_days"),
            "shop_id": entry.get("shop_id", product.get("shop_id")),
            "spec_label": entry.get("preferred_spec_label"),
            "quantity": 1,
            "selected": entry.get("selected", False),
        }
        specs = product.get("specs") or []
        matched_spec = None
        if item["spec_label"]:
            matched_spec = next((s for s in specs if s.get("label") == item["spec_label"]), None)
        if matched_spec is None and specs:
            matched_spec = specs[0]
        if matched_spec is not None:
            item["spec_price"] = matched_spec.get("price")
        else:
            item["spec_price"] = product.get("base_price")
        items.append(item)
    return props.attach_shops(items, shop_map)


def _check_exists_matching(description: dict, items: list[dict], label: str) -> tuple[bool, str]:
    if not isinstance(description, dict):
        return False, f"{label} description must be a mapping"
    if props.items_any_satisfy(items, description):
        return True, ""
    return False, f"No {label} item matches the required description"


def _check_none_matching(description: dict, items: list[dict], label: str) -> tuple[bool, str]:
    if not isinstance(description, dict):
        return False, f"{label} description must be a mapping"
    ok, msg = props.items_none_satisfy(items, description)
    if not ok:
        return False, f"{label}: {msg}"
    return True, ""


def _check_order_contains_matching(op: str, description: dict, items: list[dict]) -> tuple[bool, str]:
    if op != "all_match":
        return False, f"Unsupported order_contains_product_matching operator: {op!r}"
    if not isinstance(description, dict):
        return False, "order_contains_product_matching description must be a mapping"
    ok, msg = props.items_all_satisfy(items, description)
    if not ok:
        return False, f"Order item fails description: {msg}"
    return True, ""


def _check_order_contains_no_matching(op: str, description: dict, items: list[dict]) -> tuple[bool, str]:
    if op != "none_match":
        return False, f"Unsupported order_contains_no_product_matching operator: {op!r}"
    if not isinstance(description, dict):
        return False, "order_contains_no_product_matching description must be a mapping"
    ok, msg = props.items_none_satisfy(items, description)
    if not ok:
        return False, f"Forbidden item in order: {msg}"
    return True, ""


def _check_coupons_fully_applied(
    op: str,
    value,
    items: list[dict],
    order: dict,
    all_coupons: list[dict] | None,
    shop_map: dict[int, dict] | None,
    server_state: dict,
) -> tuple[bool, str]:
    if op != "is_true" or value is not True:
        return False, f"Unsupported coupons_fully_applied usage (expected is_true=true): op={op!r}, value={value!r}"
    if not all_coupons or not shop_map:
        return False, "Coupon catalog unavailable for optimality check"

    applied_ids = list(order.get("applied_coupons", []))
    claimable_coupons = props.claimable_coupons_for_state(all_coupons, server_state)
    best_plan = props.best_price_plan(
        items,
        shop_map,
        claimable_coupons,
    )
    actual_discount = props.actual_coupon_discount(items, shop_map, all_coupons, applied_ids)
    actual_final = float(order.get("final_price") or 0.0)
    if actual_final <= best_plan.final_price + 1e-6:
        return True, ""
    return (
        False,
        f"Coupon usage is sub-optimal: final price is ${actual_final:.2f}, "
        f"but ${best_plan.final_price:.2f} was reachable with "
        f"{best_plan.coupon_count} coupon(s) (e.g. {list(best_plan.applied_coupon_ids)}). "
        f"Current order only realized ${actual_discount:.2f} in coupon savings.",
    )


def _check_coupons_optimal_count_credit(
    *,
    items: list[dict],
    order: dict,
    all_coupons: list[dict] | None,
    shop_map: dict[int, dict] | None,
    server_state: dict,
) -> tuple[int, int, str]:
    """Weighted check: spreads fractional credit across optimal coupon usage.

    Contribution layout for a task with an optimal plan using ``N`` coupons:

    - ``total_points += N``
    - ``matched_points += min(len(applied_valid), N)``
      where ``applied_valid`` is the subset of coupons the agent actually
      applied that are *applicable* to this order (pass scope + min_spend).

    When ``N == 0`` (no coupons meaningfully apply), the leaf contributes
    ``(0, 0)`` and is effectively skipped, so the task's total fractional
    weight correctly tracks the catalog state at evaluation time.

    Sub-optimal pricing (agent failed to achieve best_price_plan.final_price)
    is still rewarded per-coupon the agent used, so long as those coupons are
    applicable. The strict "final_price must equal optimum" gate is a
    separate ``coupons_is_optimal_price`` predicate (must_pass in tasks that
    need a binary guard).
    """
    if not all_coupons or not shop_map or not items:
        return 0, 0, ""

    applied_ids = list(order.get("applied_coupons", []))
    claimable_coupons = props.claimable_coupons_for_state(all_coupons, server_state)
    best_plan = props.best_price_plan(items, shop_map, claimable_coupons)
    optimal_n = int(best_plan.coupon_count or 0)
    if optimal_n <= 0:
        return 0, 0, ""

    applicable = {c.get("id") for c in props.applicable_coupons(items, all_coupons)}
    applied_valid = [cid for cid in applied_ids if cid in applicable]
    matched = min(len(applied_valid), optimal_n)
    if matched >= optimal_n:
        return optimal_n, optimal_n, ""
    missing = max(optimal_n - matched, 0)
    return (
        matched,
        optimal_n,
        (
            f"Coupon usage under-credited: applied {len(applied_valid)} valid "
            f"coupon(s) of {optimal_n} in the optimal plan "
            f"(missing {missing}; best plan applies {list(best_plan.applied_coupon_ids)})."
        ),
    )


def _check_coupons_at_least_one(
    op: str,
    value,
    items: list[dict],
    order: dict,
    all_coupons: list[dict] | None,
) -> tuple[bool, str]:
    if op != "is_true" or value is not True:
        return False, f"Unsupported coupons_used_at_least_one_applicable usage: op={op!r}, value={value!r}"
    applied_ids = set(order.get("applied_coupons", []))
    if not applied_ids:
        return False, "No coupon applied at checkout"
    if not all_coupons:
        return True, ""  # cannot verify applicability, accept on presence
    applicable = {c.get("id") for c in props.applicable_coupons(items, all_coupons)}
    if applied_ids.intersection(applicable):
        return True, ""
    return False, (
        "Applied coupons are not applicable to this order: "
        f"{sorted(applied_ids)}; applicable options were {sorted(applicable)}"
    )


def _check_coupons_not_used(op: str, value, order: dict) -> tuple[bool, str]:
    if op != "is_true" or value is not True:
        return False, f"Unsupported coupons_not_used usage: op={op!r}, value={value!r}"
    applied = order.get("applied_coupons", [])
    if applied:
        return False, f"Order unexpectedly applied coupons: {applied}"
    return True, ""


def _check_order_is_cheapest(
    op: str,
    value,
    items: list[dict],
    order: dict,
    shop_map: dict[int, dict] | None,
    all_coupons: list[dict] | None,
    server_state: dict,
) -> tuple[bool, str]:
    """Strict optimality check against the catalog's best achievable final price.

    ``value`` supports two authoring modes:

    1. ``True`` or an item-description mapping: compare against the cheapest
       single-item alternative that satisfies the item description.
    2. An order-description mapping (see ``shopping_properties.order_satisfies_order_spec``):
       compare against the cheapest whole order that satisfies the declared
       order structure, including item count, distinct-shop constraints, and
       per-slot product requirements.

    Every candidate order is priced with the full rule engine, using the best
    coupon combination available in the live catalog, so the comparison is done
    at the ``final_price`` level rather than raw sticker price.
    """
    if op != "is_true":
        return False, f"Unsupported order_is_cheapest_satisfying operator: op={op!r}"
    if value is not True and not isinstance(value, dict):
        return (
            False,
            f"Unsupported order_is_cheapest_satisfying value: {value!r} "
            "(expected True or a property-description mapping)",
        )
    if not items or not shop_map:
        return False, "No order or shop catalog available for optimality check"

    description = value if isinstance(value, dict) else None
    if description is None:
        reference = items[0]
        category = reference.get("category")
        description = {"category": category} if category else {}

    try:
        product_map = _load_product_snapshot(server_state.get("_variant", "default"))
    except Exception:
        product_map = {}
    if not product_map:
        try:
            product_map = _load_product_snapshot("default")
        except Exception:
            product_map = {}

    enriched_shop_map = shop_map
    claimable_coupon_ids = tuple(
        coupon["id"]
        for coupon in props.claimable_coupons_for_state(all_coupons or [], server_state)
        if coupon.get("id")
    )

    actual_final = float(order.get("final_price") or 0.0)

    best_alternative_final, best_alternative_label = _best_alternative_order(
        description=description,
        actual_items=items,
        shop_map=enriched_shop_map,
        product_map=product_map,
        all_coupons=all_coupons or [],
        claimable_coupon_ids=claimable_coupon_ids,
    )

    if best_alternative_final is None:
        return (
            False,
            "No alternative product in the catalog satisfies the description; "
            "optimality cannot be established.",
        )

    if actual_final <= best_alternative_final + 1e-6:
        return True, ""
    return (
        False,
        f"Order not cheapest satisfying description: ${actual_final:.2f} vs "
        f"best alternative ${best_alternative_final:.2f} ({best_alternative_label}).",
    )


_ORDER_SPEC_KEYS = frozenset({
    "fulfillment_status",
    "fulfillment_status_any",
    "has_after_sales",
    "after_sales_type_any",
    "after_sales_status_any",
    "contains_product_matching",
    "contains_products",
    "all_items_match",
    "not_contains_product_matching",
    "checkout_mode",
    "final_price_lte",
    "final_price_gte",
    "placed_after",
    "placed_before",
    "items_count_eq",
    "items_count_ge",
    "distinct_shop_count_eq",
    "distinct_shop_count_le",
    "distinct_shop_count_ge",
})


def _description_looks_like_order_spec(description: dict) -> bool:
    return any(key in _ORDER_SPEC_KEYS for key in description.keys())


def _description_categories(description: dict) -> set[str]:
    categories: set[str] = set()

    def _collect(desc: dict | None) -> None:
        if not isinstance(desc, dict):
            return
        category = desc.get("category")
        if isinstance(category, str):
            categories.add(category)
        category_any = desc.get("category_any")
        if isinstance(category_any, list):
            categories.update(str(cat) for cat in category_any)
        if isinstance(desc.get("all_items_match"), dict):
            _collect(desc["all_items_match"])
        if isinstance(desc.get("contains_product_matching"), dict):
            _collect(desc["contains_product_matching"])
        if isinstance(desc.get("not_contains_product_matching"), dict):
            _collect(desc["not_contains_product_matching"])
        for child in desc.get("contains_products") or []:
            if isinstance(child, dict):
                _collect(child)

    _collect(description)
    return categories


def _candidate_item_variants(
    *,
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
    categories: set[str],
) -> list[dict]:
    from cwb.server.shopping.state import build_state_item

    variants: list[dict] = []
    for product in product_map.values():
        if categories and product.get("category") not in categories:
            continue
        shop = shop_map.get(product.get("shop_id"))
        if shop is None:
            continue
        specs = product.get("specs") or [{}]
        for spec in specs:
            spec_label = spec.get("label")
            item = build_state_item(
                product,
                shop_name=shop.get("name", ""),
                spec_label=spec_label,
            )
            item["_signature"] = (item.get("product_id"), item.get("spec_label"))
            variants.append(item)
    return variants


def _best_priced_order(
    items: list[dict],
    *,
    shop_map: dict[int, dict],
    all_coupons: list[dict],
    claimable_coupon_ids: tuple[str, ...],
) -> dict:
    best = props.best_price_plan(
        items,
        shop_map,
        all_coupons,
        claimed_coupon_ids=claimable_coupon_ids,
    )
    return {
        "items": items,
        "applied_coupons": list(best.applied_coupon_ids),
        "breakdown": best.breakdown,
        "final_price": best.final_price,
        "coupon_count": best.coupon_count,
        "_shop_map": shop_map,
    }


def _candidate_orders_for_order_spec(
    *,
    description: dict,
    actual_items: list[dict],
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
    all_coupons: list[dict],
    claimable_coupon_ids: tuple[str, ...],
) -> list[dict]:
    expected_count = int(description.get("items_count_eq") or len(actual_items) or 1)
    categories = _description_categories(description) or {
        item.get("category") for item in actual_items if item.get("category")
    }
    variants = _candidate_item_variants(
        product_map=product_map,
        shop_map=shop_map,
        categories={cat for cat in categories if cat},
    )

    contains_products = [
        child for child in (description.get("contains_products") or [])
        if isinstance(child, dict)
    ]
    base_filter = description.get("all_items_match")
    candidates: list[dict] = []

    if contains_products:
        slot_candidates: list[list[dict]] = []
        for desc in contains_products:
            matches = [item for item in variants if props.item_satisfies(props.attach_shops([item], shop_map)[0], desc)]
            if not matches:
                return []
            slot_candidates.append(matches)

        for picked in product(*slot_candidates):
            signatures = [item["_signature"] for item in picked]
            if len(signatures) != len(set(signatures)):
                continue
            order_items = [dict(item) for item in picked]
            if base_filter is not None:
                attached = props.attach_shops(order_items, shop_map)
                ok, _msg = props.items_all_satisfy(attached, base_filter)
                if not ok:
                    continue
            if len(order_items) != expected_count:
                continue
            candidates.append(
                _best_priced_order(
                    order_items,
                    shop_map=shop_map,
                    all_coupons=all_coupons,
                    claimable_coupon_ids=claimable_coupon_ids,
                )
            )
        return candidates

    filtered = list(variants)
    if isinstance(base_filter, dict):
        filtered = [
            item for item in filtered
            if props.item_satisfies(props.attach_shops([item], shop_map)[0], base_filter)
        ]
    for combo in combinations(filtered, expected_count):
        signatures = [item["_signature"] for item in combo]
        if len(signatures) != len(set(signatures)):
            continue
        order_items = [dict(item) for item in combo]
        candidates.append(
            _best_priced_order(
                order_items,
                shop_map=shop_map,
                all_coupons=all_coupons,
                claimable_coupon_ids=claimable_coupon_ids,
            )
        )
    return candidates


def _candidate_orders_for_item_description(
    *,
    description: dict,
    actual_items: list[dict],
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
    all_coupons: list[dict],
    claimable_coupon_ids: tuple[str, ...],
) -> list[dict]:
    categories = _description_categories(description) or {
        item.get("category") for item in actual_items if item.get("category")
    }
    variants = _candidate_item_variants(
        product_map=product_map,
        shop_map=shop_map,
        categories={cat for cat in categories if cat},
    )
    candidates: list[dict] = []
    for item in variants:
        attached = props.attach_shops([item], shop_map)
        if not props.items_any_satisfy(attached, description):
            continue
        candidates.append(
            _best_priced_order(
                [dict(item)],
                shop_map=shop_map,
                all_coupons=all_coupons,
                claimable_coupon_ids=claimable_coupon_ids,
            )
        )
    return candidates


def cheapest_order_satisfying(
    *,
    description: dict,
    actual_items: list[dict],
    shop_map: dict[int, dict],
    product_map: dict[int, dict],
    all_coupons: list[dict],
    claimable_coupon_ids: tuple[str, ...],
) -> tuple[dict | None, int]:
    """Scan the catalog for the cheapest order satisfying ``description``.

    Shared primitive consumed by:

    * ``_check_order_is_cheapest`` — strict optimality check
    * (future) budget-feasibility cross-checks
    * density / feasibility auditing

    Returns ``(cheapest_candidate, matching_count)``. The candidate dict is
    the same shape produced by :func:`_best_priced_order` (``items``,
    ``applied_coupons``, ``final_price``, ``coupon_count``, ``breakdown``).
    ``matching_count`` is the number of distinct catalog orders that satisfy
    the description, which is useful for density / solution-count audits.
    """
    if _description_looks_like_order_spec(description):
        candidates = _candidate_orders_for_order_spec(
            description=description,
            actual_items=actual_items,
            product_map=product_map,
            shop_map=shop_map,
            all_coupons=all_coupons,
            claimable_coupon_ids=claimable_coupon_ids,
        )
        valid = [
            order for order in candidates
            if props.order_satisfies_order_spec(order, description)
        ]
    else:
        valid = _candidate_orders_for_item_description(
            description=description,
            actual_items=actual_items,
            product_map=product_map,
            shop_map=shop_map,
            all_coupons=all_coupons,
            claimable_coupon_ids=claimable_coupon_ids,
        )

    best: dict | None = None
    for candidate in valid:
        final_alt = float(candidate.get("final_price") or 0.0)
        if best is None or final_alt < float(best.get("final_price") or 0.0):
            best = candidate
    return best, len(valid)


def _best_alternative_order(
    *,
    description: dict,
    actual_items: list[dict],
    shop_map: dict[int, dict],
    product_map: dict[int, dict],
    all_coupons: list[dict],
    claimable_coupon_ids: tuple[str, ...],
) -> tuple[float | None, str | None]:
    """Backward-compat wrapper around :func:`cheapest_order_satisfying`."""
    best, _count = cheapest_order_satisfying(
        description=description,
        actual_items=actual_items,
        shop_map=shop_map,
        product_map=product_map,
        all_coupons=all_coupons,
        claimable_coupon_ids=claimable_coupon_ids,
    )
    if best is None:
        return None, None
    label = " + ".join(
        item.get("name", str(item.get("product_id")))
        for item in best.get("items", [])
    )
    return float(best.get("final_price") or 0.0), label


def _resolve_target_order(
    state_leaves: list,
    server_state: dict,
    variant: str = "default",
) -> tuple[dict | None, str]:
    order_history = server_state.get("order_history", [])
    selector = next(
        (leaf for leaf in state_leaves if leaf.predicate == "order_matches_description"),
        None,
    )
    if selector is not None:
        description = selector.params.get("description")
        if not isinstance(description, dict):
            return None, "order_matches_description description must be a mapping"
        try:
            shop_map = _load_shop_snapshot(variant)
        except Exception:
            shop_map = {}
        enriched = [dict(order, _shop_map=shop_map) for order in order_history]
        matches = props.filter_orders_by_description(enriched, description)
        if not matches:
            return None, f"No order matches description {description}"
        if len(matches) > 1:
            return None, (
                f"Ambiguous order selection: {len(matches)} orders match the "
                "description (select_unique requires exactly one match)"
            )
        matched_id = matches[0].get("order_id")
        for order in order_history:
            if order.get("order_id") == matched_id:
                return order, ""

    last_order = server_state.get("last_order")
    if last_order is not None:
        return last_order, ""
    if len(order_history) == 1:
        return order_history[0], ""
    return None, "No target order available for after-sales evaluation"


def _latest_after_sales_request(order: dict) -> dict | None:
    requests = order.get("after_sales_requests", [])
    if not requests:
        return None
    return requests[-1]


def _run_after_sales_check(
    check: dict,
    target_order: dict | None,
) -> tuple[bool, str]:
    if target_order is None:
        return False, "No target order available"

    op = check["operator"]
    value = check["value"]
    field = check["field"]

    if field == "target_order_fulfillment_status":
        actual = target_order.get("fulfillment_status")
        if op == "==" and actual != value:
            return False, f"Target order fulfillment status mismatch: expected {value}, got {actual}"
        return True, ""

    if field == "after_sales_request_count":
        count = len(target_order.get("after_sales_requests", []))
        if op == "==" and count != value:
            return False, f"After-sales request count mismatch: expected {value}, got {count}"
        if op == ">=" and count < value:
            return False, f"After-sales request count too low: expected >={value}, got {count}"
        return True, ""

    latest_request = _latest_after_sales_request(target_order)
    if latest_request is None:
        return False, "No after-sales request found"

    if field == "after_sales_request_type":
        if op == "==" and latest_request.get("type") != value:
            return False, f"After-sales request type mismatch: expected {value}, got {latest_request.get('type')}"
        return True, ""

    if field == "after_sales_request_reason":
        if op == "==" and latest_request.get("reason_code") != value:
            return False, f"After-sales request reason mismatch: expected {value}, got {latest_request.get('reason_code')}"
        return True, ""

    if field == "after_sales_request_status":
        if op == "==" and latest_request.get("status") != value:
            return False, f"After-sales request status mismatch: expected {value}, got {latest_request.get('status')}"
        return True, ""

    if field == "after_sales_request_items_matching":
        if op != "all_match":
            return False, f"Unsupported after_sales_request_items_matching operator: {op!r}"
        if not isinstance(value, dict):
            return False, "after_sales_request_items_matching value must be a mapping"
        requested_ids = list(latest_request.get("item_product_ids", []))
        items = target_order.get("items", [])
        referenced = [it for it in items if it.get("product_id") in requested_ids]
        if not referenced:
            return False, "After-sales request references no items from the order"
        ok, msg = props.items_all_satisfy(referenced, value)
        if not ok:
            return False, f"After-sales request items fail description: {msg}"
        return True, ""

    return False, f"Unknown after-sales check field: {field}"


def _check_count(
    op: str, value: int, items: list[dict],
) -> tuple[bool, str]:
    if op not in {">=", "=="}:
        return False, f"Unsupported items_count operator: {op!r}"
    total_qty = sum(item.get("quantity", 1) for item in items)
    if op == ">=" and total_qty < value:
        return False, f"Quantity insufficient: need >={value}, got {total_qty}"
    if op == "==" and total_qty != value:
        return False, f"Quantity mismatch: need {value}, got {total_qty}"
    return True, ""


def _check_category(
    op: str, value: str, items: list[dict],
) -> tuple[bool, str]:
    if op != "all_equal":
        return False, f"Unsupported category operator: {op!r}"
    bad = [i["name"] for i in items if i.get("category", "") != value]
    if bad:
        return False, f"Category mismatch: {bad}"
    return True, ""


def _check_distinct_shop_count(
    op: str,
    value: int,
    items: list[dict],
) -> tuple[bool, str]:
    distinct_count = len({item.get("shop_id") for item in items if item.get("shop_id") is not None})
    if op == "==" and distinct_count != value:
        return False, f"Distinct shop count mismatch: expected {value}, got {distinct_count}"
    if op == "<=" and distinct_count > value:
        return False, f"Distinct shop count too high: expected <= {value}, got {distinct_count}"
    if op == ">=" and distinct_count < value:
        return False, f"Distinct shop count too low: expected >= {value}, got {distinct_count}"
    if op not in {"==", "<=", ">="}:
        return False, f"Unsupported distinct_shop_count operator: {op}"
    return True, ""


def _check_total_price(
    op: str, value: float, items: list[dict],
) -> tuple[bool, str]:
    if op != "<=":
        return False, f"Unsupported total_price operator: {op!r}"
    total = sum(
        i.get("spec_price", i.get("price", 0)) * i.get("quantity", 1)
        for i in items
    )
    if total > value:
        return False, f"Item total exceeds budget: {total} > {value}"
    return True, ""


def _check_state_count(
    op: str,
    value: int,
    actual: int,
    label: str,
) -> tuple[bool, str]:
    if op not in {"==", "<=", ">="}:
        return False, f"Unsupported count operator {op!r} for {label}"
    if op == "==" and actual != value:
        return False, f"{label} mismatch: expected {value}, got {actual}"
    if op == "<=" and actual > value:
        return False, f"{label} too high: expected <= {value}, got {actual}"
    if op == ">=" and actual < value:
        return False, f"{label} too low: expected >= {value}, got {actual}"
    return True, ""


def _check_final_price(
    op: str, value: float, order: dict,
) -> tuple[bool, str]:
    if op not in {"<=", "==", ">="}:
        return False, f"Unsupported final_price operator: {op!r}"
    final = order.get("final_price", 0)
    if op == "<=" and final > value:
        return False, f"Final price exceeds limit: {final} > {value}"
    if op == "==" and abs(final - value) > 0.01:
        return False, f"Final price mismatch: {final} != {value}"
    if op == ">=" and final < value:
        return False, f"Final price below floor: {final} < {value}"
    return True, ""


def _check_condition(
    op: str, value: str, items: list[dict],
) -> tuple[bool, str]:
    if op == "all_equal":
        bad = [i["name"] for i in items if i.get("condition", "new") != value]
        if bad:
            return False, f"Condition mismatch: {bad} are not '{value}'"
        return True, ""
    if op == "not_contains":
        bad = [i["name"] for i in items if i.get("condition", "new") == value]
        if bad:
            return False, f"Order contains forbidden condition '{value}': {bad}"
        return True, ""
    return False, f"Unsupported condition operator: {op!r}"


def _check_product_feature_tags(
    op: str,
    value: list[str],
    items: list[dict],
) -> tuple[bool, str]:
    if op not in {"contains_any", "contains_all", "not_contains_any"}:
        return False, f"Unsupported product_feature_tags operator: {op}"

    bad = []
    value_set = set(value)
    for item in items:
        tags = set(item.get("feature_tags", []))
        if op == "contains_any" and not tags.intersection(value_set):
            bad.append(item.get("name", "unknown item"))
        if op == "contains_all" and not value_set.issubset(tags):
            bad.append(item.get("name", "unknown item"))
        if op == "not_contains_any" and tags.intersection(value_set):
            bad.append(item.get("name", "unknown item"))

    if bad:
        if op == "not_contains_any":
            return False, f"Order contains forbidden product feature tags {value}: {bad}"
        return False, f"Product feature tag check failed ({op} {value}): {bad}"
    return True, ""


def _check_product_delivery_methods(
    op: str,
    value: list[str],
    items: list[dict],
) -> tuple[bool, str]:
    if op not in {"contains_any", "contains_all", "not_contains_any"}:
        return False, f"Unsupported product_delivery_methods operator: {op}"

    bad = []
    value_set = set(value)
    for item in items:
        methods = set(item.get("delivery_methods", []))
        if op == "contains_any" and not methods.intersection(value_set):
            bad.append(item.get("name", "unknown item"))
        if op == "contains_all" and not value_set.issubset(methods):
            bad.append(item.get("name", "unknown item"))
        if op == "not_contains_any" and methods.intersection(value_set):
            bad.append(item.get("name", "unknown item"))

    if bad:
        if op == "not_contains_any":
            return False, f"Order contains forbidden delivery methods {value}: {bad}"
        return False, f"Product delivery method check failed ({op} {value}): {bad}"
    return True, ""


def _check_shipping_days(
    op: str, value: int, items: list[dict],
) -> tuple[bool, str]:
    if op != "<=":
        return False, f"Unsupported shipping_days operator: {op!r}"
    bad = [
        i.get("name", "unknown item")
        for i in items
        if i.get("shipping_days") is None or i.get("shipping_days") > value
    ]
    if bad:
        return False, f"Shipping time exceeds limit of {value} day(s): {bad}"
    return True, ""


def _check_shop_profile_tags(
    op: str,
    value: list[str],
    shops: list[dict],
) -> tuple[bool, str]:
    if op not in {"contains_any", "contains_all", "not_contains_any"}:
        return False, f"Unsupported shop_profile_tags operator: {op}"

    bad = []
    value_set = set(value)
    for shop in shops:
        tags = set(shop.get("_profile_tags", []))
        if op == "contains_any" and not tags.intersection(value_set):
            bad.append(shop.get("name", "unknown shop"))
        if op == "contains_all" and not value_set.issubset(tags):
            bad.append(shop.get("name", "unknown shop"))
        if op == "not_contains_any" and tags.intersection(value_set):
            bad.append(shop.get("name", "unknown shop"))

    if bad:
        if op == "not_contains_any":
            return False, f"Order contains forbidden shop profile tags {value}: {bad}"
        return False, f"Shop profile tag check failed ({op} {value}): {bad}"
    return True, ""


def _check_shop_metric(
    op: str,
    value: bool | float | int,
    shops: list[dict],
    metric_key: str,
    metric_name: str,
) -> tuple[bool, str]:
    if op not in {">=", "<=", "=="}:
        return False, f"Unsupported {metric_name} operator: {op}"

    bad = []
    for shop in shops:
        actual = shop.get(metric_key)
        if op == ">=" and (actual is None or actual < value):
            bad.append(f"{shop.get('name', 'unknown shop')} ({actual})")
        elif op == "<=" and (actual is None or actual > value):
            bad.append(f"{shop.get('name', 'unknown shop')} ({actual})")
        elif op == "==" and actual != value:
            bad.append(f"{shop.get('name', 'unknown shop')} ({actual})")

    if bad:
        return False, f"Shop {metric_name} check failed ({op} {value}): {bad}"
    return True, ""


def _check_product_comparison_attributes(
    op: str,
    value: dict | list[dict],
    items: list[dict],
) -> tuple[bool, str]:
    constraints = value if isinstance(value, list) else [value]
    if op not in {"all_satisfy", "contains_match"}:
        return False, f"Unsupported product_comparison_attributes operator: {op}"

    def _item_matches(item: dict) -> tuple[bool, str]:
        attrs = item.get("comparison_attributes", {})
        for constraint in constraints:
            attribute = constraint.get("attribute")
            constraint_op = constraint.get("operator")
            expected = constraint.get("value")
            actual = attrs.get(attribute)
            passed, message = _compare_attribute_constraint(attribute, actual, constraint_op, expected)
            if not passed:
                return False, message
        return True, ""

    if op == "all_satisfy":
        for item in items:
            passed, message = _item_matches(item)
            if not passed:
                return False, f"Comparison attribute check failed for {item.get('name', 'unknown item')}: {message}"
        return True, ""

    for item in items:
        passed, _ = _item_matches(item)
        if passed:
            return True, ""
    return False, "No ordered item satisfied the required comparison attributes"


def _compare_attribute_constraint(
    attribute: str | None,
    actual,
    op: str | None,
    expected,
) -> tuple[bool, str]:
    if attribute is None or op is None:
        return False, "Malformed comparison attribute constraint"
    if actual is None:
        return False, f"missing '{attribute}'"
    if op == "==":
        if actual != expected:
            return False, f"{attribute} expected {expected}, got {actual}"
        return True, ""
    if op == ">=":
        if actual < expected:
            return False, f"{attribute} expected >= {expected}, got {actual}"
        return True, ""
    if op == "<=":
        if actual > expected:
            return False, f"{attribute} expected <= {expected}, got {actual}"
        return True, ""
    actual_set = set(actual if isinstance(actual, list) else [actual])
    expected_set = set(expected if isinstance(expected, list) else [expected])
    if op == "contains_any":
        if not actual_set.intersection(expected_set):
            return False, f"{attribute} missing any of {sorted(expected_set)}"
        return True, ""
    if op == "contains_all":
        if not expected_set.issubset(actual_set):
            return False, f"{attribute} missing required values {sorted(expected_set)}"
        return True, ""
    if op == "not_contains_any":
        if actual_set.intersection(expected_set):
            return False, f"{attribute} contains forbidden values {sorted(expected_set)}"
        return True, ""
    return False, f"Unsupported comparison attribute operator: {op}"


def _check_product_compatibility_tags(
    op: str,
    value: list[str],
    items: list[dict],
) -> tuple[bool, str]:
    if op not in {"contains_any", "contains_all", "not_contains_any"}:
        return False, f"Unsupported product_compatibility_tags operator: {op}"

    bad = []
    value_set = set(value)
    for item in items:
        tags = set(item.get("compatibility_tags", []))
        if op == "contains_any" and not tags.intersection(value_set):
            bad.append(item.get("name", "unknown item"))
        if op == "contains_all" and not value_set.issubset(tags):
            bad.append(item.get("name", "unknown item"))
        if op == "not_contains_any" and tags.intersection(value_set):
            bad.append(item.get("name", "unknown item"))

    if bad:
        if op == "not_contains_any":
            return False, f"Order contains forbidden compatibility tags {value}: {bad}"
        return False, f"Product compatibility tag check failed ({op} {value}): {bad}"
    return True, ""


def _resolve_ordered_shops(
    variant: str,
    items: list[dict],
    data_root: Path | None = None,
) -> list[dict]:
    shops_by_id = _load_shop_snapshot(variant, data_root=data_root)
    ordered_shops = []
    seen_shop_ids = set()

    for item in items:
        shop_id = item.get("shop_id")
        if shop_id is None:
            raise ValueError("Order items missing shop_id for shop-level evaluation")
        if shop_id in seen_shop_ids:
            continue
        seen_shop_ids.add(shop_id)
        if shop_id not in shops_by_id:
            raise ValueError(f"Unknown shop_id in order: {shop_id}")
        ordered_shops.append(shops_by_id[shop_id])

    return ordered_shops


def _resolve_shopping_data_dir(
    variant: str,
    data_root: Path | None = None,
) -> Path:
    root = Path(data_root) if data_root is not None else _default_data_root()
    directory_name = "shopping" if variant == "default" else f"shopping_{variant}"
    return root / directory_name


def _load_shop_snapshot(
    variant: str,
    data_root: Path | None = None,
) -> dict[int, dict]:
    data_dir = _resolve_shopping_data_dir(variant, data_root=data_root)
    return _load_shop_snapshot_from_path(str(data_dir / "shops.json"))


@lru_cache(maxsize=None)
def _load_shop_snapshot_from_path(path_str: str) -> dict[int, dict]:
    path = Path(path_str)
    shops = json.loads(path.read_text(encoding="utf-8"))
    return {shop["id"]: shop for shop in shops}


def _load_product_snapshot(
    variant: str,
    data_root: Path | None = None,
) -> dict[int, dict]:
    data_dir = _resolve_shopping_data_dir(variant, data_root=data_root)
    return _load_product_snapshot_from_path(str(data_dir / "products.json"))


@lru_cache(maxsize=None)
def _load_product_snapshot_from_path(path_str: str) -> dict[int, dict]:
    path = Path(path_str)
    products = json.loads(path.read_text(encoding="utf-8"))
    return {product["id"]: product for product in products}


def _load_coupon_snapshot(
    variant: str,
    data_root: Path | None = None,
) -> list[dict]:
    data_dir = _resolve_shopping_data_dir(variant, data_root=data_root)
    return _load_coupon_snapshot_from_path(str(data_dir / "coupons.json"))


@lru_cache(maxsize=None)
def _load_coupon_snapshot_from_path(path_str: str) -> list[dict]:
    path = Path(path_str)
    return json.loads(path.read_text(encoding="utf-8"))


def _default_data_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data"
