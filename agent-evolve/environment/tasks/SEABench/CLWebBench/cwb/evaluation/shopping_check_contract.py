"""Static validation for ``eval_config.checks`` on shopping tasks.

As of the property-based evaluation rewrite, checks on disk and in tests
must be expressed as :class:`cwb.evaluation.shopping_spec.PropertySpec`
(leaf) or :class:`cwb.evaluation.shopping_spec.LogicalSpec` (composite)
dicts. Legacy ``{field, operator, value}`` dicts are rejected with a
migration error.

Validation has two layers:

1. **Schema layer** (``parse_check_list``): shape + predicate existence +
   required param keys.
2. **Vocabulary layer**: tag / category / condition / comparison-attribute
   params are cross-checked against closed vocabularies declared in
   ``data/shopping/ontology/vocabularies.yaml`` so tasks cannot introduce
   undeclared tag strings.

:func:`validate_shopping_eval_checks` is the single entry point used by
both tests and the evaluator itself.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

from cwb.evaluation.shopping_spec import (
    PREDICATES,
    LogicalSpec,
    PropertySpec,
    SpecError,
    parse_spec,
)


# ---------------------------------------------------------------------------
# Ontology-backed vocabulary lookup (lazy + cached)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _vocabularies() -> dict[str, set[Any]]:
    try:
        from cwb.ontology import load_ontology
    except Exception:
        return {}
    try:
        ont = load_ontology()
    except Exception:
        return {}
    return {
        name: ont.vocabulary_values(name)
        for name in (
            "feature_tags",
            "shop_profile_tags",
            "compatibility_tags",
            "categories",
            "conditions",
            "variation_themes",
        )
    }


@lru_cache(maxsize=1)
def _comparison_attribute_keys() -> set[str]:
    try:
        from cwb.ontology import load_ontology
    except Exception:
        return set()
    try:
        return load_ontology().comparison_attribute_keys()
    except Exception:
        return set()


# (namespace, predicate) -> vocab name for tag-list predicates
_TAG_PREDICATE_TO_VOCAB: dict[tuple[str, str], str] = {
    ("order", "product_feature_tags_contains_any"): "feature_tags",
    ("order", "product_feature_tags_contains_all"): "feature_tags",
    ("order", "product_feature_tags_not_contains_any"): "feature_tags",
    ("order", "shop_profile_tags_contains_any"): "shop_profile_tags",
    ("order", "shop_profile_tags_contains_all"): "shop_profile_tags",
    ("order", "shop_profile_tags_not_contains_any"): "shop_profile_tags",
    ("order", "product_compatibility_tags_contains_any"): "compatibility_tags",
    ("order", "product_compatibility_tags_contains_all"): "compatibility_tags",
    ("order", "product_compatibility_tags_not_contains_any"): "compatibility_tags",
}


def _validate_closed_set(
    prefix: str,
    field: str,
    values: Iterable[Any],
    vocab_name: str,
    errors: list[str],
) -> None:
    vocabularies = _vocabularies()
    allowed = vocabularies.get(vocab_name)
    if not allowed:
        return
    if not isinstance(values, (list, tuple, set)):
        errors.append(
            f"{prefix}: params.{field} must be a list, got {type(values).__name__}"
        )
        return
    bad = [v for v in values if v not in allowed]
    if bad:
        errors.append(
            f"{prefix}: params.{field} references undeclared {vocab_name}: {sorted(bad)}"
        )


_COMPARISON_ATTR_OPS = frozenset({
    "==", "!=", ">=", "<=", ">", "<",
    "contains_any", "contains_all", "not_contains_any",
})


def _validate_comparison_attribute_constraint(
    prefix: str,
    constraint: dict,
    errors: list[str],
) -> None:
    if not isinstance(constraint, dict):
        errors.append(f"{prefix}: comparison constraint must be a mapping")
        return
    attr = constraint.get("attribute")
    keys = _comparison_attribute_keys()
    if keys and attr not in keys:
        errors.append(
            f"{prefix}: comparison attribute {attr!r} not in ontology "
            f"(declared: {sorted(keys)})"
        )
    op = constraint.get("operator")
    if op not in _COMPARISON_ATTR_OPS:
        errors.append(
            f"{prefix}: comparison operator {op!r} not supported"
        )


def _validate_description(prefix: str, description: Any, errors: list[str]) -> None:
    """Sanity-check a product / order property description dict.

    The description grammar itself is intentionally open (see
    ``cwb.evaluation.shopping_properties``), so we only guard the subset
    that maps to ontology-vocabulary slots (tag lists, categories,
    comparison attributes). Unknown description keys pass through as-is so
    the underlying property matcher retains authoring flexibility.
    """
    if not isinstance(description, dict):
        errors.append(f"{prefix}: description must be a mapping")
        return

    tag_slots = {
        "feature_tags_any": "feature_tags",
        "feature_tags_all": "feature_tags",
        "feature_tags_not_any": "feature_tags",
        "shop_profile_tags_any": "shop_profile_tags",
        "shop_profile_tags_all": "shop_profile_tags",
        "shop_profile_tags_not_any": "shop_profile_tags",
        "compatibility_tags_any": "compatibility_tags",
        "compatibility_tags_all": "compatibility_tags",
        "compatibility_tags_not_any": "compatibility_tags",
    }
    for key, vocab in tag_slots.items():
        if key in description:
            _validate_closed_set(prefix, key, description.get(key) or [], vocab, errors)

    vocabularies = _vocabularies()
    category_slot = description.get("category")
    if category_slot is not None:
        categories = vocabularies.get("categories") or set()
        if categories and category_slot not in categories:
            errors.append(
                f"{prefix}: description.category={category_slot!r} not in ontology categories"
            )
    if "category_any" in description:
        categories = vocabularies.get("categories") or set()
        for cat in description.get("category_any") or []:
            if categories and cat not in categories:
                errors.append(
                    f"{prefix}: description.category_any={cat!r} not in ontology categories"
                )

    condition_slot = description.get("condition")
    if isinstance(condition_slot, str):
        conditions = vocabularies.get("conditions") or set()
        if conditions and condition_slot not in conditions:
            errors.append(
                f"{prefix}: description.condition={condition_slot!r} not in ontology conditions"
            )

    if "comparison_attributes" in description:
        for idx, constraint in enumerate(description.get("comparison_attributes") or []):
            _validate_comparison_attribute_constraint(
                f"{prefix}.comparison_attributes[{idx}]", constraint, errors,
            )

    # Recurse into nested order/product descriptions.
    for nested_key in (
        "contains_product_matching",
        "not_contains_product_matching",
    ):
        nested = description.get(nested_key)
        if isinstance(nested, dict):
            _validate_description(f"{prefix}.{nested_key}", nested, errors)


def _validate_params(
    prefix: str,
    spec: PropertySpec,
    errors: list[str],
) -> None:
    pspec = PREDICATES[(spec.namespace, spec.predicate)]
    params = spec.params
    vocab = _TAG_PREDICATE_TO_VOCAB.get((spec.namespace, spec.predicate))
    if vocab is not None:
        _validate_closed_set(prefix, "tags", params.get("tags") or [], vocab, errors)

    if spec.predicate == "category_all_equal":
        vocabularies = _vocabularies()
        allowed = vocabularies.get("categories")
        if allowed and params.get("value") not in allowed:
            errors.append(
                f"{prefix}: params.value={params.get('value')!r} not in ontology categories"
            )

    if spec.predicate in {"condition_all_equal", "condition_not_contains"}:
        vocabularies = _vocabularies()
        allowed = vocabularies.get("conditions")
        if allowed and params.get("value") not in allowed:
            errors.append(
                f"{prefix}: params.value={params.get('value')!r} not in ontology conditions"
            )

    if spec.predicate in {
        "product_comparison_attributes_all_satisfy",
        "product_comparison_attributes_contains_match",
    }:
        constraints = params.get("constraints") or []
        if not isinstance(constraints, list):
            errors.append(f"{prefix}: params.constraints must be a list")
        else:
            for idx, constraint in enumerate(constraints):
                _validate_comparison_attribute_constraint(
                    f"{prefix}.constraints[{idx}]", constraint, errors,
                )

    if pspec.value_key == "description":
        desc = params.get("description")
        if desc is None and spec.predicate == "order_is_cheapest_satisfying":
            # Legacy shorthand (no description) is allowed here.
            return
        _validate_description(f"{prefix}.description", desc, errors)


_WEIGHTED_PREDICATES_TOP_LEVEL_ONLY = frozenset({
    # These predicates contribute a variable number of points determined at
    # evaluation time. Nesting them inside a LogicalSpec would collapse that
    # signal into a binary gate, so the contract rejects it.
    "coupons_optimal_count_credit",
})


def _validate_spec(prefix: str, spec, errors: list[str], *, depth: int = 0) -> None:
    if isinstance(spec, PropertySpec):
        if depth > 0 and spec.predicate in _WEIGHTED_PREDICATES_TOP_LEVEL_ONLY:
            errors.append(
                f"{prefix}: predicate {spec.namespace}.{spec.predicate} is weighted "
                f"and must appear at the top level of eval_config.checks "
                f"(cannot be nested inside a LogicalSpec)"
            )
            return
        _validate_params(prefix, spec, errors)
        return
    assert isinstance(spec, LogicalSpec)
    for idx, child in enumerate(spec.of):
        _validate_spec(f"{prefix}.of[{idx}]", child, errors, depth=depth + 1)


def validate_shopping_eval_checks(checks: list, *, strict: bool = True) -> list[str]:
    """Return human-readable errors for invalid spec entries (empty if OK).

    Accepts the raw list from ``task.eval_config.checks``. Each entry must
    be a ``PropertySpec`` or ``LogicalSpec`` dict (see
    :mod:`cwb.evaluation.shopping_spec`).

    ``strict=True`` rejects legacy ``{field, operator, value}`` dicts. The
    runtime evaluator, task YAML, and shopping-focused tests all use this
    mode now that the shopping rewrite has cut over to spec-only checks.
    Authoring bridges and explicit migration tests can still pass
    ``strict=False`` when they intentionally exercise legacy conversion.
    """
    errors: list[str] = []
    if not isinstance(checks, list):
        return [f"checks: expected a list, got {type(checks).__name__}"]
    for idx, entry in enumerate(checks):
        prefix = f"checks[{idx}]"
        try:
            spec = parse_spec(entry, path=prefix, strict=strict)
        except SpecError as exc:
            errors.append(str(exc))
            continue
        _validate_spec(prefix, spec, errors)
    return errors


__all__ = ["validate_shopping_eval_checks"]
