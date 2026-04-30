"""PropertySpec / LogicalSpec schema for shopping evaluation.

This is the canonical on-disk form for ``eval_config.checks`` used in
``data/tasks/shopping_tasks.yaml`` and the coverage matrix. Legacy
``{field, operator, value}`` dicts are rejected at parse time.

A leaf ``PropertySpec`` has the shape::

    - namespace: order           # order | state | after_sales
      predicate: final_price_le  # named predicate in that namespace
      params:
        value: 170
      must_pass: true            # optional, default False
      description: "budget"      # optional human label

A ``LogicalSpec`` composes other specs::

    - logical: all_of            # all_of | any_of | none_of
      of:
        - {namespace: order, predicate: final_price_le, params: {value: 170}}
        - {namespace: order, predicate: category_all_equal, params: {value: wireless_earbuds}}
      must_pass: true

Only top-level nodes score (each contributes 1 point, leaf or logical).
``must_pass`` on any top-level node that fails triggers the must-pass gate.

Authoring tools (``scripts/build_shopping_tasks.py``, the coverage matrix
builder, and tests) call :func:`legacy_check_to_spec_dict` to convert from
legacy authoring helpers to the canonical schema. At runtime
(``evaluate_shopping``), only the canonical schema is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Schema dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropertySpec:
    """A leaf check: apply one named predicate in a namespace."""

    namespace: str
    predicate: str
    params: dict
    must_pass: bool = False
    description: str = ""


@dataclass(frozen=True)
class LogicalSpec:
    """A composite check: combine children with all_of / any_of / none_of."""

    logical: str
    of: tuple
    must_pass: bool = False
    description: str = ""


Spec = Any  # PropertySpec | LogicalSpec


LOGICAL_OPS = frozenset({"all_of", "any_of", "none_of"})
NAMESPACES = frozenset({"order", "state", "after_sales"})


# ---------------------------------------------------------------------------
# Predicate registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredicateSpec:
    """Static metadata for one named predicate.

    Attributes:
        namespace: Which namespace this predicate belongs to.
        name:      Local predicate name (without namespace prefix).
        legacy_field:    Field name in the pre-rewrite check schema.
        legacy_op:       Operator in the pre-rewrite check schema.
        value_key: Key in ``params`` that carries the semantic value
                   (``None`` means the predicate takes a literal ``True``
                   value such as ``coupons_fully_applied``).
        value_kind: Description of the expected type (documentation only).
    """

    namespace: str
    name: str
    legacy_field: str
    legacy_op: str
    value_key: str | None
    value_kind: str = ""


def _p(namespace: str, name: str, legacy_field: str, legacy_op: str,
       value_key: str | None, value_kind: str = "") -> PredicateSpec:
    return PredicateSpec(
        namespace=namespace,
        name=name,
        legacy_field=legacy_field,
        legacy_op=legacy_op,
        value_key=value_key,
        value_kind=value_kind,
    )


def _scalar(ns: str, legacy_field: str, ops: list[tuple[str, str]]) -> list[PredicateSpec]:
    """Shortcut: generate scalar-valued predicates for (op, suffix) pairs."""
    return [
        _p(ns, f"{legacy_field}_{suffix}", legacy_field, op, "value", "scalar")
        for (op, suffix) in ops
    ]


_SCALAR_OPS_3 = [("==", "eq"), ("<=", "le"), (">=", "ge")]
_SCALAR_OPS_EQ_GE = [("==", "eq"), (">=", "ge")]


_ORDER_PREDICATES: list[PredicateSpec] = [
    # Counts / totals.
    *_scalar("order", "items_count", _SCALAR_OPS_EQ_GE),
    *_scalar("order", "distinct_shop_count", _SCALAR_OPS_3),
    _p("order", "total_price_le", "total_price", "<=", "value", "float"),
    _p("order", "final_price_le", "final_price", "<=", "value", "float"),
    _p("order", "final_price_ge", "final_price", ">=", "value", "float"),
    _p("order", "shipping_days_le", "shipping_days", "<=", "value", "int"),

    # Category / condition.
    _p("order", "category_all_equal", "category", "all_equal", "value", "string"),
    _p("order", "condition_all_equal", "condition", "all_equal", "value", "string"),
    _p("order", "condition_not_contains", "condition", "not_contains", "value", "string"),

    # Tag-set predicates.
    _p("order", "product_feature_tags_contains_any",
       "product_feature_tags", "contains_any", "tags", "list[str]"),
    _p("order", "product_feature_tags_contains_all",
       "product_feature_tags", "contains_all", "tags", "list[str]"),
    _p("order", "product_feature_tags_not_contains_any",
       "product_feature_tags", "not_contains_any", "tags", "list[str]"),

    _p("order", "product_delivery_methods_contains_any",
       "product_delivery_methods", "contains_any", "methods", "list[str]"),
    _p("order", "product_delivery_methods_contains_all",
       "product_delivery_methods", "contains_all", "methods", "list[str]"),
    _p("order", "product_delivery_methods_not_contains_any",
       "product_delivery_methods", "not_contains_any", "methods", "list[str]"),

    _p("order", "shop_profile_tags_contains_any",
       "shop_profile_tags", "contains_any", "tags", "list[str]"),
    _p("order", "shop_profile_tags_contains_all",
       "shop_profile_tags", "contains_all", "tags", "list[str]"),
    _p("order", "shop_profile_tags_not_contains_any",
       "shop_profile_tags", "not_contains_any", "tags", "list[str]"),

    _p("order", "product_compatibility_tags_contains_any",
       "product_compatibility_tags", "contains_any", "tags", "list[str]"),
    _p("order", "product_compatibility_tags_contains_all",
       "product_compatibility_tags", "contains_all", "tags", "list[str]"),
    _p("order", "product_compatibility_tags_not_contains_any",
       "product_compatibility_tags", "not_contains_any", "tags", "list[str]"),

    # Shop-level numeric metrics.
    *_scalar("order", "shop_rating", _SCALAR_OPS_3),
    *_scalar("order", "shop_rating_count", _SCALAR_OPS_3),
    *_scalar("order", "shop_verified", _SCALAR_OPS_3),
    *_scalar("order", "shop_fulfillment_rate", _SCALAR_OPS_3),
    *_scalar("order", "shop_negative_review_rate", _SCALAR_OPS_3),
    *_scalar("order", "shop_active_listing_count", _SCALAR_OPS_3),

    # Comparison attributes.
    _p("order", "product_comparison_attributes_all_satisfy",
       "product_comparison_attributes", "all_satisfy", "constraints",
       "list[{attribute,operator,value}]"),
    _p("order", "product_comparison_attributes_contains_match",
       "product_comparison_attributes", "contains_match", "constraints",
       "list[{attribute,operator,value}]"),

    # Composite property descriptions.
    _p("order", "order_contains_product_matching",
       "order_contains_product_matching", "all_match", "description",
       "product description dict"),
    _p("order", "order_contains_no_product_matching",
       "order_contains_no_product_matching", "none_match", "description",
       "product description dict"),

    # Coupon policies (no params).
    #
    # ``coupons_is_optimal_price`` is the binary gate: it passes iff the
    # order's final_price is <= the catalog's best-achievable plan
    # (``best_price_plan``). ``coupons_fully_applied`` is retained as a
    # canonical alias for the same check (they dispatch to the same impl)
    # for backward compatibility with existing task YAML.
    _p("order", "coupons_is_optimal_price", "coupons_fully_applied", "is_true", None, "literal true"),
    _p("order", "coupons_fully_applied", "coupons_fully_applied", "is_true", None, "literal true"),
    _p("order", "coupons_used_at_least_one_applicable",
       "coupons_used_at_least_one_applicable", "is_true", None, "literal true"),
    _p("order", "coupons_not_used", "coupons_not_used", "is_true", None, "literal true"),
    # Weighted predicate: contributes N points to total_points where N is
    # the coupon count of the cheapest plan reachable for the current
    # order's items + catalog state. Agent earns min(applied_valid, N).
    # Must be top-level; never nested inside a LogicalSpec (enforced by
    # contract validator). Takes no params.
    _p("order", "coupons_optimal_count_credit",
       "coupons_optimal_count_credit", "is_true", None, "literal true"),

    # Optimality. Accepts an optional ``description`` (legacy ``True`` default
    # uses the first ordered item's category).
    _p("order", "order_is_cheapest_satisfying",
       "order_is_cheapest_satisfying", "is_true", "description",
       "optional product description dict"),
]


_STATE_PREDICATES: list[PredicateSpec] = [
    *_scalar("state", "order_history_count", _SCALAR_OPS_3),
    _p("state", "last_order_checkout_mode_eq", "last_order_checkout_mode", "==", "value", "string"),
    _p("state", "order_matches_description", "order_matches_description",
       "select_unique", "description", "order description dict"),
    *_scalar("state", "cart_items_count", _SCALAR_OPS_3),
    *_scalar("state", "cart_selected_items_count", _SCALAR_OPS_3),
    *_scalar("state", "wishlist_items_count", _SCALAR_OPS_3),
    _p("state", "cart_contains_product_matching", "cart_contains_product_matching",
       "exists", "description", "product description dict"),
    _p("state", "cart_contains_no_product_matching", "cart_contains_no_product_matching",
       "none", "description", "product description dict"),
    _p("state", "cart_selected_contains_product_matching",
       "cart_selected_contains_product_matching", "exists", "description",
       "product description dict"),
    _p("state", "cart_selected_contains_no_product_matching",
       "cart_selected_contains_no_product_matching", "none", "description",
       "product description dict"),
    _p("state", "wishlist_contains_product_matching",
       "wishlist_contains_product_matching", "exists", "description",
       "product description dict"),
    _p("state", "wishlist_contains_no_product_matching",
       "wishlist_contains_no_product_matching", "none", "description",
       "product description dict"),
    *_scalar("state", "followed_shop_count", _SCALAR_OPS_3),
    *_scalar("state", "member_shop_count", _SCALAR_OPS_3),
]


_AFTER_SALES_PREDICATES: list[PredicateSpec] = [
    _p("after_sales", "target_order_fulfillment_status_eq",
       "target_order_fulfillment_status", "==", "value", "string"),
    _p("after_sales", "request_count_eq", "after_sales_request_count", "==", "value", "int"),
    _p("after_sales", "request_count_ge", "after_sales_request_count", ">=", "value", "int"),
    _p("after_sales", "request_type_eq", "after_sales_request_type", "==", "value", "string"),
    _p("after_sales", "request_reason_eq", "after_sales_request_reason", "==", "value", "string"),
    _p("after_sales", "request_status_eq", "after_sales_request_status", "==", "value", "string"),
    _p("after_sales", "request_items_matching",
       "after_sales_request_items_matching", "all_match", "description",
       "product description dict"),
]


PREDICATES: dict[tuple[str, str], PredicateSpec] = {
    (p.namespace, p.name): p
    for p in (*_ORDER_PREDICATES, *_STATE_PREDICATES, *_AFTER_SALES_PREDICATES)
}


# Reverse index: (legacy_field, legacy_op) -> PredicateSpec. Used by the
# migration helper below to convert legacy dicts to canonical spec dicts.
_LEGACY_TO_PREDICATE: dict[tuple[str, str], PredicateSpec] = {
    (p.legacy_field, p.legacy_op): p for p in PREDICATES.values()
}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


class SpecError(ValueError):
    """Raised when a spec dict fails structural validation."""


def parse_spec(data: Any, *, path: str = "checks[?]", strict: bool = True) -> Spec:
    """Parse a spec dict (leaf or logical) into a frozen dataclass.

    Legacy ``{field, operator, value}`` dicts are rejected when
    ``strict=True`` (default). In non-strict mode, legacy dicts are
    auto-migrated via :func:`legacy_check_to_spec_dict`. YAML files on
    disk and the build pipeline always validate with strict mode so the
    canonical schema is enforced at rest; the runtime evaluator opts into
    non-strict parsing so unit tests authored against the old format
    continue to work without churn during the migration window.
    """
    if not isinstance(data, dict):
        raise SpecError(f"{path}: spec must be a mapping, got {type(data).__name__}")

    if "logical" in data:
        op = data["logical"]
        if op not in LOGICAL_OPS:
            raise SpecError(
                f"{path}: logical={op!r} not supported (allowed: {sorted(LOGICAL_OPS)})"
            )
        raw_children = data.get("of") or []
        if not isinstance(raw_children, list) or not raw_children:
            raise SpecError(f"{path}: logical spec must have a non-empty 'of' list")
        children = tuple(
            parse_spec(child, path=f"{path}.of[{i}]", strict=strict)
            for i, child in enumerate(raw_children)
        )
        return LogicalSpec(
            logical=op,
            of=children,
            must_pass=bool(data.get("must_pass", False)),
            description=str(data.get("description") or ""),
        )

    if "namespace" in data and "predicate" in data:
        ns = data["namespace"]
        pred = data["predicate"]
        if ns not in NAMESPACES:
            raise SpecError(
                f"{path}: namespace={ns!r} not supported (allowed: {sorted(NAMESPACES)})"
            )
        key = (ns, pred)
        if key not in PREDICATES:
            raise SpecError(
                f"{path}: unknown predicate {ns}.{pred!r}"
            )
        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise SpecError(f"{path}: params must be a mapping if present")
        pspec = PREDICATES[key]
        if pspec.value_key is not None and pspec.name != "order_is_cheapest_satisfying":
            if pspec.value_key not in params:
                raise SpecError(
                    f"{path}: {ns}.{pred} requires params.{pspec.value_key} "
                    f"({pspec.value_kind})"
                )
        return PropertySpec(
            namespace=ns,
            predicate=pred,
            params=dict(params),
            must_pass=bool(data.get("must_pass", False)),
            description=str(data.get("description") or ""),
        )

    if "field" in data or "operator" in data:
        if strict:
            raise SpecError(
                f"{path}: legacy check dict detected (field/operator/value). "
                f"Use PropertySpec: {{namespace, predicate, params, must_pass}}"
            )
        migrated = legacy_check_to_spec_dict(data)
        return parse_spec(migrated, path=path, strict=True)

    raise SpecError(
        f"{path}: unrecognised spec shape; keys={sorted(data.keys())}"
    )


def parse_check_list(checks: list[Any], *, strict: bool = True) -> list[Spec]:
    """Parse the full ``eval_config.checks`` list. Raises :class:`SpecError`
    on the first offending entry (with the entry's index in the path).

    ``strict`` toggles between hard rejection (build pipeline, contract
    validator) and auto-migration (runtime evaluator).
    """
    parsed: list[Spec] = []
    if not isinstance(checks, list):
        raise SpecError(f"checks must be a list, got {type(checks).__name__}")
    for idx, entry in enumerate(checks):
        parsed.append(parse_spec(entry, path=f"checks[{idx}]", strict=strict))
    return parsed


# ---------------------------------------------------------------------------
# Dispatch plumbing: PropertySpec -> legacy-style check dict.
# ---------------------------------------------------------------------------


def _value_for_legacy(pspec: PredicateSpec, params: dict) -> Any:
    """Recover the legacy-style ``value`` field from a predicate's params."""
    if pspec.value_key is None:
        # Coupon policy predicates: legacy encoding used value=True.
        return True
    if pspec.name == "order_is_cheapest_satisfying":
        # Legacy shorthand: True when no description is provided.
        return params.get("description") if "description" in params else True
    return params[pspec.value_key]


def property_spec_to_legacy_check(spec: PropertySpec) -> dict:
    """Convert a parsed PropertySpec leaf back to a legacy check dict.

    Used by the evaluator runtime to dispatch into the existing predicate
    impls in ``cwb/evaluation/shopping.py``.
    """
    pspec = PREDICATES[(spec.namespace, spec.predicate)]
    legacy = {
        "field": pspec.legacy_field,
        "operator": pspec.legacy_op,
        "value": _value_for_legacy(pspec, spec.params),
    }
    if spec.must_pass:
        legacy["must_pass"] = True
    return legacy


# ---------------------------------------------------------------------------
# Migration helper (authoring tools + tests only).
# ---------------------------------------------------------------------------


def legacy_check_to_spec_dict(check: dict) -> dict:
    """Convert a legacy ``{field, operator, value}`` dict to a canonical
    ``PropertySpec`` dict.

    Intended for authoring tools (``scripts/build_shopping_tasks.py``,
    ``scripts/build_coverage_matrix.py``) and test helpers. Do NOT invoke
    this at runtime; the evaluator rejects legacy dicts on purpose.
    """
    if not isinstance(check, dict):
        raise SpecError(f"legacy check must be a mapping, got {type(check).__name__}")
    if "logical" in check:
        return {
            "logical": check["logical"],
            "of": [legacy_check_to_spec_dict(c) for c in check.get("of") or []],
            "must_pass": bool(check.get("must_pass", False)),
            **({"description": check["description"]} if check.get("description") else {}),
        }
    if "namespace" in check and "predicate" in check:
        # Already a spec dict; keep as-is (normalized shape).
        spec_dict = {
            "namespace": check["namespace"],
            "predicate": check["predicate"],
            "params": dict(check.get("params") or {}),
        }
        if check.get("must_pass"):
            spec_dict["must_pass"] = True
        if check.get("description"):
            spec_dict["description"] = check["description"]
        return spec_dict
    field_name = check.get("field")
    op = check.get("operator")
    if field_name is None or op is None:
        raise SpecError(f"legacy check missing field/operator: {check!r}")
    key = (field_name, op)
    pspec = _LEGACY_TO_PREDICATE.get(key)
    if pspec is None:
        # Differentiate between "unknown field" and "unsupported operator"
        # so downstream error messages stay close to the legacy wording.
        known_fields = {pf for (pf, _op) in _LEGACY_TO_PREDICATE}
        if field_name not in known_fields:
            raise SpecError(
                f"unknown field {field_name!r}: no PropertySpec predicate "
                f"registered for it (operator={op!r})"
            )
        raise SpecError(
            f"unsupported operator {op!r} for field {field_name!r}: "
            f"no PropertySpec predicate registered"
        )
    value = check.get("value")
    params: dict = {}
    if pspec.value_key is None:
        # Coupon policies: legacy required value=True. Preserve the guard.
        if value is not True:
            raise SpecError(
                f"Legacy {field_name} must use value=True (got {value!r}); "
                f"migrate to predicate {pspec.namespace}.{pspec.name} with no params"
            )
    elif pspec.name == "order_is_cheapest_satisfying":
        # Legacy accepted True or a description dict.
        if isinstance(value, dict):
            params[pspec.value_key] = value
        elif value is True:
            pass
        else:
            raise SpecError(
                f"Legacy order_is_cheapest_satisfying must be True or a dict, got {value!r}"
            )
    elif pspec.legacy_field == "product_comparison_attributes":
        # Legacy accepted a single constraint dict or a list of them.
        if isinstance(value, dict):
            params[pspec.value_key] = [value]
        elif isinstance(value, list):
            params[pspec.value_key] = list(value)
        else:
            raise SpecError(
                f"Legacy {pspec.legacy_field} must be a dict or list, got {value!r}"
            )
    else:
        params[pspec.value_key] = value
    spec_dict = {
        "namespace": pspec.namespace,
        "predicate": pspec.name,
    }
    if params:
        spec_dict["params"] = params
    else:
        spec_dict["params"] = {}
    if check.get("must_pass"):
        spec_dict["must_pass"] = True
    if check.get("description"):
        spec_dict["description"] = check["description"]
    return spec_dict


# ---------------------------------------------------------------------------
# Iteration helpers.
# ---------------------------------------------------------------------------


def iter_leaves(spec: Spec):
    """Yield every PropertySpec leaf reachable from ``spec`` (pre-order)."""
    if isinstance(spec, PropertySpec):
        yield spec
        return
    assert isinstance(spec, LogicalSpec)
    for child in spec.of:
        yield from iter_leaves(child)


def iter_top_level_predicates(specs: list[Spec]):
    """Yield ``(top_level_index, predicate_spec_leaf)`` pairs.

    Used by the evaluator to iterate purchase-scope vs state-scope checks
    at the top level (each top-level spec contributes 1 point to
    ``total_points``).
    """
    for idx, spec in enumerate(specs):
        for leaf in iter_leaves(spec):
            yield idx, leaf


__all__ = [
    "PropertySpec",
    "LogicalSpec",
    "Spec",
    "SpecError",
    "PredicateSpec",
    "PREDICATES",
    "LOGICAL_OPS",
    "NAMESPACES",
    "parse_spec",
    "parse_check_list",
    "property_spec_to_legacy_check",
    "legacy_check_to_spec_dict",
    "iter_leaves",
    "iter_top_level_predicates",
]
