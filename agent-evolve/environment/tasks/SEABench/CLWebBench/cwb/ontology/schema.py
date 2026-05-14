"""Ontology schema loader and catalog validator.

Loads ``data/shopping/ontology/{vocabularies.yaml, namespaces/*.yaml}`` and
validates the live JSON catalog (``data/shopping/{products,shops,coupons}.json``)
against the declared field types and controlled vocabularies.

Goals:
  * Fail fast when a catalog value references an undeclared tag / enum.
  * Serve as the single source-of-truth for Phase 2 predicates & rules.
  * Preserve additive extensibility: adding a feature tag or comparison key
    requires only a YAML edit and passes without code change.

Design non-goals:
  * Parsing derived expressions (``derived[*].expr``) into executable form.
    Phase 2 introduces ``cwb/ontology/predicates.py`` which promotes derived
    expressions to callable predicates. For now the loader only validates
    that derived.expr strings are present and non-empty.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml

DEFAULT_ONTOLOGY_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "shopping" / "ontology"
)


class OntologyValidationError(Exception):
    """Raised when the ontology itself or a catalog value is malformed."""

    def __init__(self, message: str, errors: Sequence[str] | None = None) -> None:
        super().__init__(message)
        self.errors: list[str] = list(errors or [])

    def __str__(self) -> str:  # pragma: no cover - formatting only
        base = super().__str__()
        if not self.errors:
            return base
        return base + "\n  - " + "\n  - ".join(self.errors)


# ---------------------------------------------------------------------------
# Ontology object model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttributeDecl:
    name: str
    type: str  # "string" | "int" | "float" | "bool" | "list[string]"
    values: tuple[Any, ...] | None = None
    values_ref: str | None = None
    min: float | int | None = None
    max: float | int | None = None


@dataclass(frozen=True)
class FieldDecl:
    name: str
    kind: str  # enum | tag_set | attribute_map | record | record_list | ref | list | int | float | bool | string | dict | datetime
    required: bool = False
    default: Any = None
    values: tuple[Any, ...] | None = None
    values_ref: str | None = None
    vocabulary_ref: str | None = None
    schema_ref: str | None = None
    schema: tuple["FieldDecl", ...] | None = None
    namespace: str | None = None
    element_kind: str | None = None
    element_namespace: str | None = None
    min: float | int | None = None
    max: float | int | None = None
    case_insensitive: bool = False
    json_key: str | None = None
    optional: bool = False
    notes: str | None = None


@dataclass(frozen=True)
class Namespace:
    name: str
    description: str
    fields: dict[str, FieldDecl]
    derived: dict[str, dict]


@dataclass(frozen=True)
class Ontology:
    vocabularies: dict[str, dict]
    namespaces: dict[str, Namespace]

    # convenience accessors ------------------------------------------------

    def vocabulary_values(self, name: str) -> set[Any]:
        v = self.vocabularies.get(name)
        if v is None:
            raise OntologyValidationError(f"Unknown vocabulary: {name!r}")
        if v["kind"] in {"enum", "tag_set"}:
            return set(v.get("values") or [])
        raise OntologyValidationError(
            f"Vocabulary {name!r} is not enum/tag_set (kind={v.get('kind')!r})"
        )

    def enum_values(self, name: str) -> set[Any]:
        return self.vocabulary_values(name)

    def tag_vocabulary(self, name: str) -> set[Any]:
        return self.vocabulary_values(name)

    def comparison_attribute(self, key: str) -> AttributeDecl:
        schema = self.vocabularies.get("comparison_attributes")
        if schema is None:
            raise OntologyValidationError("Missing vocabulary: comparison_attributes")
        keys = schema.get("keys") or {}
        entry = keys.get(key)
        if entry is None:
            raise OntologyValidationError(f"Unknown comparison attribute: {key!r}")
        return AttributeDecl(
            name=key,
            type=entry["type"],
            values=tuple(entry.get("values") or ()) if entry.get("values") is not None else None,
            values_ref=entry.get("values_ref"),
            min=entry.get("min"),
            max=entry.get("max"),
        )

    def comparison_attribute_keys(self) -> set[str]:
        schema = self.vocabularies.get("comparison_attributes")
        if schema is None:
            return set()
        return set((schema.get("keys") or {}).keys())


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


_LEAF_KINDS = {"enum", "tag_set", "int", "float", "bool", "string", "dict", "datetime", "ref", "attribute_map"}


def _parse_field(name: str, raw: dict) -> FieldDecl:
    if not isinstance(raw, dict):
        raise OntologyValidationError(
            f"Field {name!r} must be a mapping, got {type(raw).__name__}"
        )
    kind = raw.get("kind")
    if not isinstance(kind, str):
        raise OntologyValidationError(f"Field {name!r} missing 'kind'")
    schema = None
    if kind in {"record", "record_list"}:
        sub_raw = raw.get("schema")
        if sub_raw is None:
            raise OntologyValidationError(
                f"Field {name!r} kind={kind} requires 'schema'"
            )
        schema = tuple(
            _parse_field(sub_name, sub_body)
            for sub_name, sub_body in sub_raw.items()
        )
    return FieldDecl(
        name=name,
        kind=kind,
        required=bool(raw.get("required", False)),
        default=raw.get("default"),
        values=tuple(raw["values"]) if "values" in raw and isinstance(raw["values"], list) else None,
        values_ref=raw.get("values_ref"),
        vocabulary_ref=raw.get("vocabulary_ref"),
        schema_ref=raw.get("schema_ref"),
        schema=schema,
        namespace=raw.get("namespace"),
        element_kind=raw.get("element_kind"),
        element_namespace=raw.get("element_namespace"),
        min=raw.get("min"),
        max=raw.get("max"),
        case_insensitive=bool(raw.get("case_insensitive", False)),
        json_key=raw.get("json_key"),
        optional=bool(raw.get("optional", False)),
        notes=raw.get("notes"),
    )


def _parse_namespace(path: Path) -> Namespace:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "namespace" not in data:
        raise OntologyValidationError(
            f"Namespace file {path} must have top-level 'namespace'"
        )
    fields_raw = data.get("fields") or {}
    fields = {
        field_name: _parse_field(field_name, body)
        for field_name, body in fields_raw.items()
    }
    derived = data.get("derived") or {}
    if not isinstance(derived, dict):
        raise OntologyValidationError(
            f"{data['namespace']}.derived must be a mapping"
        )
    for dname, dbody in derived.items():
        if not isinstance(dbody, dict) or not isinstance(dbody.get("expr"), str):
            raise OntologyValidationError(
                f"{data['namespace']}.derived.{dname} must have string 'expr'"
            )
    return Namespace(
        name=data["namespace"],
        description=data.get("description", ""),
        fields=fields,
        derived=derived,
    )


def load_ontology(root_dir: Path | str | None = None) -> Ontology:
    root = Path(root_dir) if root_dir is not None else DEFAULT_ONTOLOGY_DIR
    vocab_path = root / "vocabularies.yaml"
    if not vocab_path.exists():
        raise OntologyValidationError(f"Missing {vocab_path}")
    vocabularies = yaml.safe_load(vocab_path.read_text(encoding="utf-8")) or {}
    if not isinstance(vocabularies, dict):
        raise OntologyValidationError(
            f"{vocab_path} must contain a top-level mapping"
        )
    ns_dir = root / "namespaces"
    if not ns_dir.is_dir():
        raise OntologyValidationError(f"Missing directory {ns_dir}")

    namespaces: dict[str, Namespace] = {}
    for path in sorted(ns_dir.glob("*.yaml")):
        ns = _parse_namespace(path)
        if ns.name in namespaces:
            raise OntologyValidationError(f"Duplicate namespace: {ns.name}")
        namespaces[ns.name] = ns

    # Sanity: every values_ref / vocabulary_ref / schema_ref / element_namespace
    # must resolve.
    errors: list[str] = []
    for ns in namespaces.values():
        for fld in ns.fields.values():
            _check_refs(ns.name, fld, vocabularies, namespaces, errors)
    if errors:
        raise OntologyValidationError(
            "Ontology definition errors", errors=errors
        )

    return Ontology(vocabularies=vocabularies, namespaces=namespaces)


def _check_refs(
    ns_name: str,
    fld: FieldDecl,
    vocabularies: dict[str, dict],
    namespaces: dict[str, Namespace],
    errors: list[str],
) -> None:
    path = f"{ns_name}.{fld.name}"
    if fld.values_ref and fld.values_ref not in vocabularies:
        errors.append(f"{path}: values_ref {fld.values_ref!r} not in vocabularies")
    if fld.vocabulary_ref and fld.vocabulary_ref not in vocabularies:
        errors.append(f"{path}: vocabulary_ref {fld.vocabulary_ref!r} not in vocabularies")
    if fld.schema_ref and fld.schema_ref not in vocabularies:
        errors.append(f"{path}: schema_ref {fld.schema_ref!r} not in vocabularies")
    if fld.namespace and fld.namespace not in namespaces:
        errors.append(f"{path}: ref namespace {fld.namespace!r} missing")
    if fld.element_namespace and fld.element_namespace not in namespaces:
        errors.append(f"{path}: element_namespace {fld.element_namespace!r} missing")
    if fld.schema:
        for sub in fld.schema:
            _check_refs(ns_name, sub, vocabularies, namespaces, errors)


# ---------------------------------------------------------------------------
# Catalog validation
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        self.errors.append(message)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            raise OntologyValidationError(
                "Catalog validation failed", errors=self.errors
            )


def validate_catalog(
    ontology: Ontology,
    *,
    products: Iterable[dict],
    shops: Iterable[dict],
    coupons: Iterable[dict] | None = None,
) -> ValidationReport:
    report = ValidationReport()

    # --- vocabularies --------------------------------------------------------
    def vocab_values(name: str) -> set[Any]:
        entry = ontology.vocabularies.get(name)
        if entry is None:
            report.add(f"vocabulary {name!r} missing")
            return set()
        return set(entry.get("values") or [])

    categories = vocab_values("categories")
    conditions = vocab_values("conditions")
    feature_tags = vocab_values("feature_tags")
    shop_profile_tags = vocab_values("shop_profile_tags")
    compatibility_tags = vocab_values("compatibility_tags")
    variation_themes = vocab_values("variation_themes")

    comparison_schema = (
        ontology.vocabularies.get("comparison_attributes") or {}
    ).get("keys") or {}

    # --- products ------------------------------------------------------------
    for prod in products:
        pid = prod.get("id", "?")
        if prod.get("category") not in categories:
            report.add(
                f"products[id={pid}].category {prod.get('category')!r} not in categories vocabulary"
            )
        if prod.get("condition") not in conditions:
            report.add(
                f"products[id={pid}].condition {prod.get('condition')!r} not in conditions vocabulary"
            )
        for tag in prod.get("feature_tags") or []:
            if tag not in feature_tags:
                report.add(
                    f"products[id={pid}].feature_tags has undeclared tag {tag!r}"
                )
        for tag in prod.get("compatibility_tags") or []:
            if tag not in compatibility_tags:
                report.add(
                    f"products[id={pid}].compatibility_tags has undeclared tag {tag!r}"
                )
        theme = prod.get("variation_theme")
        if theme is not None:
            normalized = str(theme).lower()
            if normalized not in variation_themes:
                report.add(
                    f"products[id={pid}].variation_theme {theme!r} not in variation_themes (case-insensitive)"
                )
        comp_attrs = prod.get("comparison_attributes") or {}
        for key, value in comp_attrs.items():
            decl = comparison_schema.get(key)
            if decl is None:
                report.add(
                    f"products[id={pid}].comparison_attributes has undeclared key {key!r}"
                )
                continue
            _check_attribute_value(
                report,
                f"products[id={pid}].comparison_attributes.{key}",
                value,
                decl,
                ontology,
            )
        # Specs schema
        specs = prod.get("specs") or []
        if not isinstance(specs, list) or not specs:
            report.add(f"products[id={pid}].specs must be non-empty list")
        else:
            for idx, spec in enumerate(specs):
                if not isinstance(spec, dict):
                    report.add(
                        f"products[id={pid}].specs[{idx}] must be a mapping"
                    )
                    continue
                if not isinstance(spec.get("label"), str) or not spec.get("label"):
                    report.add(
                        f"products[id={pid}].specs[{idx}] missing string 'label'"
                    )
                price = spec.get("price")
                if not isinstance(price, (int, float)) or price < 0:
                    report.add(
                        f"products[id={pid}].specs[{idx}] price must be non-negative number"
                    )

    # --- shops ---------------------------------------------------------------
    for shop in shops:
        sid = shop.get("id", "?")
        # profile tags are stored under `_profile_tags` in legacy JSON
        tags = shop.get("_profile_tags")
        if tags is None:
            tags = (shop.get("profile") or {}).get("hard_tags") or []
        for tag in tags or []:
            if tag not in shop_profile_tags:
                report.add(
                    f"shops[id={sid}].profile.hard_tags has undeclared tag {tag!r}"
                )
        for promo in shop.get("promotions") or []:
            ptype = promo.get("type")
            if ptype not in vocab_values("shop_promotion_types"):
                report.add(
                    f"shops[id={sid}].promotions has undeclared type {ptype!r}"
                )

    # --- coupons -------------------------------------------------------------
    if coupons is not None:
        sources = vocab_values("coupon_sources")
        dtypes = vocab_values("coupon_discount_types")
        claim_methods = vocab_values("coupon_claim_methods")
        for coupon in coupons:
            cid = coupon.get("id", "?")
            if coupon.get("source") not in sources:
                report.add(
                    f"coupons[id={cid}].source {coupon.get('source')!r} not in coupon_sources"
                )
            if coupon.get("discount_type") not in dtypes:
                report.add(
                    f"coupons[id={cid}].discount_type {coupon.get('discount_type')!r} not in coupon_discount_types"
                )
            method = coupon.get("claim_method", "direct")
            if method not in claim_methods:
                report.add(
                    f"coupons[id={cid}].claim_method {method!r} not in coupon_claim_methods"
                )

    return report


def _check_attribute_value(
    report: ValidationReport,
    path: str,
    value: Any,
    decl: dict,
    ontology: Ontology,
) -> None:
    type_tag = decl.get("type")
    if type_tag == "string":
        if not isinstance(value, str):
            report.add(f"{path} must be string, got {type(value).__name__}")
            return
        allowed = set(decl.get("values") or [])
        values_ref = decl.get("values_ref")
        if values_ref:
            allowed = allowed | ontology.vocabulary_values(values_ref)
        if allowed and value not in allowed:
            report.add(f"{path} value {value!r} not in allowed set")
    elif type_tag == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            report.add(f"{path} must be int, got {type(value).__name__}")
            return
        if decl.get("min") is not None and value < decl["min"]:
            report.add(f"{path} {value} below min {decl['min']}")
        if decl.get("max") is not None and value > decl["max"]:
            report.add(f"{path} {value} above max {decl['max']}")
        if decl.get("values") and value not in decl["values"]:
            report.add(f"{path} value {value} not in allowed set {decl['values']}")
    elif type_tag == "float":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            report.add(f"{path} must be float, got {type(value).__name__}")
            return
        if decl.get("min") is not None and value < decl["min"]:
            report.add(f"{path} {value} below min {decl['min']}")
        if decl.get("max") is not None and value > decl["max"]:
            report.add(f"{path} {value} above max {decl['max']}")
    elif type_tag == "bool":
        if not isinstance(value, bool):
            report.add(f"{path} must be bool, got {type(value).__name__}")
    elif type_tag == "list[string]":
        if not isinstance(value, list):
            report.add(f"{path} must be list, got {type(value).__name__}")
            return
        allowed = set(decl.get("values") or [])
        for item in value:
            if not isinstance(item, str):
                report.add(f"{path} element {item!r} must be string")
                continue
            if allowed and item not in allowed:
                report.add(f"{path} element {item!r} not in allowed set")
    elif type_tag in ("int|string", "string|int"):
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            report.add(f"{path} must be int or string, got {type(value).__name__}")
            return
        declared = decl.get("values") or []
        if declared:
            allowed_str = {str(v) for v in declared}
            if str(value) not in allowed_str:
                report.add(f"{path} value {value!r} not in allowed set")
    else:
        report.add(f"{path} declared type {type_tag!r} not supported by validator")


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------


def load_default_catalog(shopping_dir: Path | str | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    base = Path(shopping_dir) if shopping_dir else Path(__file__).resolve().parents[2] / "data" / "shopping"
    products = json.loads((base / "products.json").read_text(encoding="utf-8"))
    shops = json.loads((base / "shops.json").read_text(encoding="utf-8"))
    coupons = json.loads((base / "coupons.json").read_text(encoding="utf-8"))
    return products, shops, coupons
