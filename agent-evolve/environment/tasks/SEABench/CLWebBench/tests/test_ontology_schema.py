"""Phase 1 ontology schema + catalog contract.

Guarantees:
  * `data/shopping/ontology/` loads without structural errors.
  * Every category / condition / feature tag / shop profile tag /
    compatibility tag / variation theme / comparison attribute key used in
    the live catalog is declared in the ontology (and vice versa for enums).
  * `data/shopping/products.json` + `shops.json` + `coupons.json` pass the
    declarative type checks against the ontology.
  * The declared namespaces cover every entity the rule engine will reference
    (`item`, `shop`, `cart`, `order`, `after_sales`, `coupon`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cwb.ontology import Ontology, load_ontology, validate_catalog
from cwb.ontology.schema import load_default_catalog


REPO_ROOT = Path(__file__).resolve().parents[1]
SHOPPING_DIR = REPO_ROOT / "data" / "shopping"


@pytest.fixture(scope="module")
def ontology() -> Ontology:
    return load_ontology()


@pytest.fixture(scope="module")
def catalog() -> tuple[list[dict], list[dict], list[dict]]:
    return load_default_catalog(SHOPPING_DIR)


# ---------------------------------------------------------------------------
# Structural tests
# ---------------------------------------------------------------------------


def test_required_namespaces_present(ontology: Ontology) -> None:
    for name in ("item", "shop", "cart", "order", "after_sales", "coupon"):
        assert name in ontology.namespaces, f"namespace {name!r} missing"


def test_vocabularies_nonempty(ontology: Ontology) -> None:
    for vocab in (
        "categories",
        "conditions",
        "variation_themes",
        "feature_tags",
        "shop_profile_tags",
        "compatibility_tags",
        "coupon_sources",
        "coupon_discount_types",
        "coupon_claim_methods",
        "shop_promotion_types",
        "fulfillment_statuses",
        "after_sales_types",
        "after_sales_reasons",
        "after_sales_statuses",
        "checkout_modes",
    ):
        assert ontology.vocabulary_values(vocab), f"{vocab} is empty"


def test_comparison_attributes_are_complete(ontology: Ontology) -> None:
    schema = ontology.vocabularies["comparison_attributes"]
    assert schema["kind"] == "attribute_schema"
    for key, decl in (schema["keys"] or {}).items():
        assert "type" in decl, f"comparison_attribute {key!r} missing type"


# ---------------------------------------------------------------------------
# Catalog conformance
# ---------------------------------------------------------------------------


def test_catalog_conforms_to_ontology(
    ontology: Ontology, catalog: tuple[list[dict], list[dict], list[dict]]
) -> None:
    products, shops, coupons = catalog
    report = validate_catalog(
        ontology, products=products, shops=shops, coupons=coupons
    )
    if not report.ok:
        pytest.fail(
            "catalog diverges from ontology:\n  - " + "\n  - ".join(report.errors)
        )


def test_live_catalog_feature_and_shop_tags_are_declared(
    ontology: Ontology, catalog: tuple[list[dict], list[dict], list[dict]]
) -> None:
    products, shops, _coupons = catalog
    declared = ontology.tag_vocabulary("feature_tags")
    used: set[str] = set()
    for prod in products:
        used |= set(prod.get("feature_tags") or [])
    undeclared = used - declared
    assert not undeclared, f"feature_tags used but not declared: {sorted(undeclared)}"

    declared = ontology.tag_vocabulary("shop_profile_tags")
    used = set()
    for shop in shops:
        used |= set(shop.get("_profile_tags") or [])
    undeclared = used - declared
    assert not undeclared, f"shop_profile_tags used but not declared: {sorted(undeclared)}"


def test_live_catalog_compatibility_tags_are_declared(
    ontology: Ontology, catalog: tuple[list[dict], list[dict], list[dict]]
) -> None:
    products, _shops, _c = catalog
    declared = ontology.tag_vocabulary("compatibility_tags")
    used: set[str] = set()
    for prod in products:
        used |= set(prod.get("compatibility_tags") or [])
    undeclared = used - declared
    assert not undeclared, f"compatibility_tags used but not declared: {sorted(undeclared)}"


def test_live_catalog_comparison_keys_are_declared(
    ontology: Ontology, catalog: tuple[list[dict], list[dict], list[dict]]
) -> None:
    products, *_ = catalog
    declared = ontology.comparison_attribute_keys()
    used: set[str] = set()
    for prod in products:
        used |= set((prod.get("comparison_attributes") or {}).keys())
    undeclared = used - declared
    assert not undeclared, f"comparison_attributes keys used but not declared: {sorted(undeclared)}"


# ---------------------------------------------------------------------------
# Derived-expression sanity
# ---------------------------------------------------------------------------


def test_all_derived_expressions_are_nonempty(ontology: Ontology) -> None:
    for ns_name, ns in ontology.namespaces.items():
        for dname, dbody in ns.derived.items():
            expr = dbody.get("expr")
            assert isinstance(expr, str) and expr.strip(), (
                f"{ns_name}.derived.{dname} has empty expression"
            )
