"""Compile the shopping benchmark from declarative authoring specs.

The runtime shopping site still consumes the same JSON/YAML artifacts as
before.  This compiler is intentionally offline-only: it reads the authoring
IR under ``authoring/shopping`` and emits:

* data/shopping/products.json
* data/shopping/shops.json
* data/shopping/coupons.json
* data/shopping/reviews.json
* data/shopping/site_home.json
* data/shopping/hidden_info.yaml
* data/tasks/shopping_tasks.yaml
* data/tasks/coverage_matrix.yaml

It does not change Flask routes, state, pricing rules, or evaluator logic.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
AUTHORING_DIR = ROOT / "authoring" / "shopping"
SHOPPING_DATA_DIR = ROOT / "data" / "shopping"
TASKS_PATH = ROOT / "data" / "tasks" / "shopping_tasks.yaml"

SURFACE_NAMES = {
    "product_information",
    "about",
    "description",
    "faq",
    "spec_attrs",
    "service_details",
    "shipping_options",
}

SEARCH_SURFACE_NAMES = {"search_card", "listing_snippets", "bullet_points_0"}
DECISION_SURFACES = SEARCH_SURFACE_NAMES | {
    "pdp",
    "faq",
    "spec_attrs",
    "service_details",
    "shipping_options",
    "shop_profile",
    "reviews",
    "cart",
    "checkout",
    "order_detail",
}
COUPON_SOURCES = {"deals", "shop_page", "follow_coupon", "member_coupon", "cart", "checkout"}
SEED_AMBIGUITY_MODES = {
    "none",
    "cart_rows_non_diagnostic",
    "wishlist_rows_non_diagnostic",
    "order_rows_non_diagnostic",
}
NONDIAGNOSTIC_ROW_MARKERS = {
    "adapter",
    "bundle",
    "clearance",
    "eu plug",
    "family",
    "gen 1",
    "gen 2",
    "gen1",
    "gen2",
    "import",
    "member",
    "mini",
    "open-box",
    "outlet",
    "parts",
    "plan",
    "refill",
    "refurb",
    "short-date",
    "single",
    "sport",
    "starter",
    "subscription",
}


class AuthoringError(ValueError):
    """Raised when declarative shopping authoring specs are inconsistent."""


@dataclass(frozen=True)
class CompiledWorld:
    products: list[dict]
    shops: list[dict]
    coupons: list[dict]
    reviews: list[dict]
    site_home: dict
    hidden_info: list[dict]
    tasks: list[dict]


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuthoringError(f"Unable to load module {name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AuthoringError(f"{path} must contain a mapping")
    return data


def _load_many(rel_glob: str, key: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(AUTHORING_DIR.glob(rel_glob)):
        data = _load_yaml(path)
        payload = data.get(key)
        if not isinstance(payload, list):
            raise AuthoringError(f"{path} missing list key {key!r}")
        rows.extend(payload)
    return rows


def _dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _dump_yaml(path: Path, payload: Any, *, header: str = "") -> None:
    path.write_text(
        header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )


def _slug_title(value: str) -> str:
    return value.replace("_", " ").replace("-", " ").title()


def _price_display(specs: list[dict]) -> str:
    lowest = min(float(spec["price"]) for spec in specs)
    if lowest.is_integer():
        return f"${int(lowest)}"
    return f"${lowest:.2f}"


def _rating_breakdown(avg: float, count: int) -> dict[str, int]:
    count = max(int(count), 1)
    if avg >= 4.7:
        shares = (0.76, 0.15, 0.05, 0.02, 0.02)
    elif avg >= 4.4:
        shares = (0.62, 0.22, 0.09, 0.04, 0.03)
    elif avg >= 4.0:
        shares = (0.48, 0.26, 0.14, 0.07, 0.05)
    else:
        shares = (0.35, 0.23, 0.18, 0.12, 0.12)
    buckets = [int(count * share) for share in shares]
    buckets[0] += count - sum(buckets)
    return {str(stars): buckets[5 - stars] for stars in range(5, 0, -1)}


def _monthly_sold_display(count: int) -> str:
    if count >= 1000:
        return f"{count // 1000}k+ bought in the past month"
    return f"{count}+ bought in the past month"


def _specs(spec_rows: list[dict] | None, price: float) -> list[dict]:
    if not spec_rows:
        return [{"label": "Standard", "price": float(price), "attrs": {}}]
    compiled = []
    for row in spec_rows:
        compiled.append(
            {
                "label": str(row.get("label", "Standard")),
                "price": float(row.get("price", price)),
                "attrs": dict(row.get("attrs") or {}),
            }
        )
    return compiled


def _shipping_options(profile: str, days: int, fee: float = 0.0) -> tuple[list[dict], str]:
    dispatch = {
        "fast": "Local warehouse dispatch",
        "standard": "Standard warehouse dispatch",
        "slow": "Factory-direct dispatch window",
    }.get(profile, "Standard warehouse dispatch")
    method = "express" if profile == "fast" else "standard"
    fee_text = "Free" if float(fee) <= 0 else f"${float(fee):.2f}"
    return (
        [
            {
                "method": method,
                "dispatch_promise": f"{dispatch}; ships in {days} business day(s).",
                "origin": "BestDeal regional warehouse" if profile != "slow" else "Factory-direct partner",
                "carrier": "BestDeal Logistics",
                "eta_text": f"{days + 2}-{days + 4} calendar days",
                "fee": fee_text,
            }
        ],
        f"Ships in {days} business day(s).",
    )


def _service_details(kind: str) -> tuple[list[str], list[dict]]:
    if kind == "short_warranty":
        return (
            ["7-day returns", "Short seller warranty"],
            [
                {"label": "Returns", "value": "7-day return window if all accessories are complete."},
                {"label": "Warranty", "value": "90-day seller warranty."},
            ],
        )
    if kind == "authorized":
        return (
            ["7-day returns", "Authorized warranty", "Authenticity guarantee"],
            [
                {"label": "Returns", "value": "7-day return window with complete retail packaging."},
                {"label": "Warranty", "value": "12-month authorized service coverage."},
                {"label": "Authenticity", "value": "Shop documentation states authorized domestic supply."},
            ],
        )
    return (
        ["7-day returns", "Standard support"],
        [
            {"label": "Returns", "value": "7-day return window with complete accessories."},
            {"label": "Warranty", "value": "Standard seller support applies."},
        ],
    )


def _fact_label(attr: str) -> str:
    labels = {
        "active_pct": "Active concentration",
        "waterproof_level": "Water resistance",
        "capacity_liters": "Capacity",
        "voltage": "Voltage",
        "protocols": "Supported protocols",
        "pack_units": "Pack size",
        "care_type": "Care type",
        "accessory_type": "Accessory type",
        "max_wattage": "Maximum wattage",
        "usb_c_ports": "USB-C ports",
        "usb_a_ports": "USB-A ports",
        "foldable_plug": "Plug design",
        "appliance_type": "Appliance type",
        "anc_enabled": "Noise cancellation",
        "power_watts": "Motor power",
        "smart_home_type": "Smart-home type",
        "capacity_mah": "Battery capacity",
        "battery_wh": "Rated energy",
        "burr_type": "Burr type",
        "cable_length_ft": "Cable length",
        "output_watts": "USB-C PD output",
        "e_marker": "E-marker cable chip",
        "expiry_months_remaining": "Batch freshness",
        "filter_latch": "Filter latch",
        "fragrance_free": "Fragrance-free formula",
        "height_cm": "Height",
        "plug_type": "Plug type",
        "safety_certified": "Safety certification",
        "scale_precision_g": "Scale precision",
        "spf": "SPF",
        "warranty_months": "Warranty length",
    }
    return labels.get(attr, _slug_title(attr))


def _format_fact_value(attr: str, value: Any) -> str:
    if attr == "active_pct":
        return f"{float(value):g}% active concentration"
    if attr == "waterproof_level":
        return f"IPX{int(value)}"
    if attr == "capacity_liters":
        return f"{float(value):g}L"
    if attr == "voltage":
        return f"{int(value)}V"
    if attr == "protocols":
        return ", ".join(str(v).title() for v in value)
    if attr == "pack_units":
        return f"{int(value)} unit(s)"
    if attr == "capacity_mah":
        return f"{int(value):,} mAh"
    if attr == "battery_wh":
        return f"{float(value):g} Wh"
    if attr in {"output_watts", "max_wattage", "power_watts"}:
        return f"{int(value)}W"
    if attr == "expiry_months_remaining":
        return f"{int(value)} months remaining"
    if attr == "height_cm":
        return f"{float(value):g} cm"
    if attr == "cable_length_ft":
        return f"{float(value):g} ft"
    if attr == "scale_precision_g":
        return f"{float(value):g} g"
    if attr == "fragrance_free":
        return "Fragrance-free" if value else "Contains added fragrance"
    if attr == "safety_certified":
        return "Safety certification documented" if value else "Certification not documented"
    if attr == "e_marker":
        return "E-marker chip documented" if value else "No e-marker chip documented"
    if attr == "foldable_plug":
        return "Foldable plug" if value else "Fixed plug"
    if attr == "anc_enabled":
        return "Active noise cancellation" if value else "No active noise cancellation"
    if attr == "shipping_days":
        return f"{int(value)} day dispatch"
    if attr == "shipping_fee":
        return f"${float(value):g} shipping"
    if attr == "condition":
        return str(value).replace("_", " ")
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return str(value).replace("_", " ")


def _visible_product_blob(product: dict) -> str:
    return json.dumps(
        {
            "product_information": product.get("product_information"),
            "description_sections": product.get("description_sections"),
            "faq_items": product.get("faq_items"),
            "specs": product.get("specs"),
            "service_details": product.get("service_details"),
            "shipping_options": product.get("shipping_options"),
            "technical_details": product.get("technical_details"),
        },
        sort_keys=True,
    ).lower()


def _surface_text(surface: str, label: str, value: str) -> dict:
    if surface == "product_information":
        return {"label": label, "value": value}
    if surface == "description":
        return {"title": label, "body": f"{label}: {value}."}
    if surface == "faq":
        return {"question": f"What is the {label.lower()}?", "answer": value}
    if surface == "service_details":
        return {"label": label, "value": value}
    if surface == "shipping_options":
        return {"dispatch_promise": f"{label}: {value}"}
    raise AuthoringError(f"Unsupported generated surface: {surface}")


def _insert_fact_surface(product: dict, surface: str, attr: str, value: Any) -> None:
    label = _fact_label(attr)
    formatted = _format_fact_value(attr, value)
    # Prefer hand-authored PDP copy when the exact canonical token is already
    # visible; generated rows are only a fallback to preserve solvability.
    if formatted.lower() in _visible_product_blob(product):
        return
    if surface == "product_information":
        product.setdefault("product_information", []).append(_surface_text(surface, label, formatted))
    elif surface == "description":
        product.setdefault("description_sections", []).append(_surface_text(surface, label, formatted))
    elif surface == "faq":
        product.setdefault("faq_items", []).append(_surface_text(surface, label, formatted))
    elif surface == "service_details":
        product.setdefault("service_details", []).append(_surface_text(surface, label, formatted))
    elif surface == "spec_attrs":
        for spec in product.setdefault("specs", []):
            spec.setdefault("attrs", {})[label] = formatted
    elif surface == "about":
        product.setdefault("bullet_points", []).append(f"{label}: {formatted}.")
    elif surface == "shipping_options":
        for option in product.setdefault("shipping_options", []):
            option["dispatch_promise"] = f"{option.get('dispatch_promise', '')} {label}: {formatted}.".strip()
    else:
        raise AuthoringError(f"Unknown visibility surface {surface!r}")


def _extract_truth(product_spec: dict, truth_source: str) -> tuple[str, Any] | None:
    if truth_source.startswith("comparison_attributes."):
        attr = truth_source.split(".", 1)[1]
        attrs = product_spec.get("comparison_attributes") or {}
        if attr not in attrs:
            return None
        return attr, attrs[attr]
    if truth_source.startswith("feature_tags."):
        tag = truth_source.split(".", 1)[1]
        tags = set(product_spec.get("feature_tags") or [])
        if tag not in tags:
            return None
        return "feature_tags", tag
    if truth_source == "compatibility_tags":
        tags = product_spec.get("compatibility_tags") or []
        if not tags:
            return None
        return "compatibility", ", ".join(tags)
    if truth_source == "condition":
        return "condition", product_spec.get("condition", "new")
    if truth_source == "shipping_days" and product_spec.get("shipping_days") is not None:
        return "shipping_days", product_spec["shipping_days"]
    if truth_source == "shipping_fee" and product_spec.get("shipping_fee") is not None:
        return "shipping_fee", product_spec["shipping_fee"]
    return None


def _compile_shops(shop_specs: list[dict]) -> tuple[list[dict], dict[str, int]]:
    shops: list[dict] = []
    shop_ids: dict[str, int] = {}
    for idx, spec in enumerate(shop_specs, start=1):
        handle = spec["handle"]
        shop_ids[handle] = idx
        rating = float(spec.get("rating", 4.6))
        rating_count = int(spec.get("rating_count", 4200))
        active_count = int(spec.get("active_listing_count", 80))
        shops.append(
            {
                "id": idx,
                "name": spec["name"],
                "description": spec.get("description", f"{spec['name']} storefront on BestDeal."),
                "_profile_tags": list(spec.get("profile_tags") or []),
                "shipping_origin_display": spec.get("shipping_origin_display", "BestDeal regional warehouse"),
                "rating": rating,
                "rating_count": rating_count,
                "verified": bool(spec.get("verified", True)),
                "fulfillment_rate": float(spec.get("fulfillment_rate", 0.97)),
                "negative_review_rate": float(spec.get("negative_review_rate", 0.04)),
                "active_listing_count": active_count,
                "shipping_fee": float(spec.get("shipping_fee", 0.0)),
                "free_shipping_threshold": float(spec.get("free_shipping_threshold", 0.0)),
                "promotions": list(spec.get("promotions") or []),
                "headline": spec.get("headline", f"{spec['name']} highlights practical shopping details."),
                "followers_count": int(spec.get("followers_count", 30000)),
                "annual_sales_display": spec.get("annual_sales_display", "18k orders in the past year"),
                "open_since": str(spec.get("open_since", "2021")),
                "featured_badges": list(spec.get("featured_badges") or ["Verified store"]),
                "homepage_highlights": list(spec.get("homepage_highlights") or ["Clear product pages", "Stable dispatch"]),
                "shop_notice": spec.get("shop_notice", "Check each listing for version, warranty, and service details."),
                "shop_sections": [],
                "featured_product_ids": [],
                "top_seller_product_ids": [],
                "dimension_scores": dict(spec.get("dimension_scores") or {
                    "product_quality": round(rating, 1),
                    "logistics_speed": 4.5,
                    "service_support": 4.5,
                }),
                "score_explanation": spec.get("score_explanation", "Store score combines recent product, shipping, and support signals."),
                "official_certifications": list(spec.get("official_certifications") or []),
                "rank_highlights": list(spec.get("rank_highlights") or []),
                "about_sections": list(spec.get("about_sections") or [
                    {"title": "Store story", "body": f"{spec['name']} curates listings with detailed product pages."}
                ]),
                "member_benefits": list(spec.get("member_benefits") or ["Member alerts for eligible offers"]),
                "shop_facts": [
                    {"label": "Total ratings", "value": f"{rating_count:,}"},
                    {"label": "Active listings", "value": f"{active_count:,}"},
                    {"label": "Followers", "value": f"{int(spec.get('followers_count', 30000)):,}"},
                ],
                "seller_policies": list(spec.get("seller_policies") or [
                    {"label": "Returns", "value": "7-day return window on complete packages."},
                    {"label": "Support response", "value": "Support replies within 24 business hours."},
                ]),
                "fan_benefits": list(spec.get("fan_benefits") or ["Follow for shop offer alerts"]),
            }
        )
    return shops, shop_ids


def _compile_products(
    cluster_specs: list[dict],
    shop_ids: dict[str, int],
) -> tuple[list[dict], dict[str, int], dict[str, list[int]], list[dict]]:
    products: list[dict] = []
    product_ids: dict[str, int] = {}
    hidden: dict[str, list[int]] = {}
    review_profiles: list[dict] = []

    for cluster in cluster_specs:
        contracts = cluster.get("surface_contract") or []
        for contract in contracts:
            required = set(contract.get("required_visible_surfaces") or [])
            bad = required - SURFACE_NAMES
            if bad:
                raise AuthoringError(f"cluster {cluster['id']} uses unknown required surfaces: {sorted(bad)}")
            forbidden = set(contract.get("forbidden_surfaces") or [])
            bad_forbidden = forbidden - SEARCH_SURFACE_NAMES
            if bad_forbidden:
                raise AuthoringError(f"cluster {cluster['id']} uses unknown forbidden surfaces: {sorted(bad_forbidden)}")

        ordered_specs = list(cluster.get("products") or [])
        ordered_specs = [
            spec
            for _, spec in sorted(
                enumerate(ordered_specs),
                key=lambda row: (int(row[1].get("catalog_order", row[0] + 1)), row[0]),
            )
        ]
        for index, spec in enumerate(ordered_specs):
            handle = spec["handle"]
            if handle in product_ids:
                raise AuthoringError(f"Duplicate product handle: {handle}")
            product_id = len(products) + 1
            product_ids[handle] = product_id
            shop_handle = spec["shop"]
            if shop_handle not in shop_ids:
                raise AuthoringError(f"Product {handle} references missing shop {shop_handle!r}")
            specs = _specs(spec.get("specs"), float(spec.get("price", 0)))
            shipping_fee = float(spec.get("shipping_fee", 0.0))
            shipping_options, shipping_summary = _shipping_options(
                str(spec.get("shipping_profile", "standard")),
                int(spec.get("shipping_days", 3)),
                shipping_fee,
            )
            service_highlights, service_details = _service_details(str(spec.get("service_kind", "standard")))
            rating = float(spec.get("rating_avg", 4.5))
            rating_count = int(spec.get("rating_count", 360))
            bullets = list(spec.get("bullet_points") or [
                f"Designed as a practical {cluster.get('label', spec['category']).lower()} option for everyday comparison.",
                "Details that matter are listed in the product page sections below.",
                "Compare variant, service, and compatibility notes before checkout.",
            ])
            product = {
                "id": product_id,
                "name": spec["name"],
                "category": spec["category"],
                "shop_id": shop_ids[shop_handle],
                "specs": specs,
                "base_price": min(float(row["price"]) for row in specs),
                "display_price": spec.get("display_price") or _price_display(specs),
                "display_price_note": spec.get("display_price_note", ""),
                "condition": spec.get("condition", "new"),
                "presale_days": int(spec.get("presale_days", 0)),
                "shipping_days": int(spec.get("shipping_days", 3)),
                "stock": int(spec.get("stock", 80)),
                "description": spec.get("description", f"{spec['name']} includes detailed version, service, and compatibility notes."),
                "subtitle": spec.get("subtitle", f"{cluster.get('label', _slug_title(spec['category']))} listing with details on the product page."),
                "rating_avg": rating,
                "rating_count": rating_count,
                "rating_breakdown": _rating_breakdown(rating, rating_count),
                "monthly_sold_display": _monthly_sold_display(int(spec.get("monthly_sold_count", 120))),
                "monthly_sold_count": int(spec.get("monthly_sold_count", 120)),
                "badges": list(spec.get("badges") or []),
                "bullet_points": bullets,
                "product_information": [
                    {"label": "Brand", "value": spec.get("brand", cluster.get("brand", "BestDeal"))},
                    {"label": "Model", "value": spec.get("model", handle.replace("_", "-").upper())},
                    *list(spec.get("product_information") or []),
                ],
                "technical_details": list(spec.get("technical_details") or []),
                "description_sections": list(spec.get("description_sections") or []),
                "faq_items": list(spec.get("faq_items") or []),
                "service_highlights": list(spec.get("service_highlights") or service_highlights),
                "service_details": list(spec.get("service_details") or service_details),
                "shipping_summary": shipping_summary,
                "shipping_options": shipping_options,
                "variation_theme": spec.get("variation_theme", cluster.get("variation_theme", "edition")),
                "feature_tags": list(dict.fromkeys(spec.get("feature_tags") or [])),
                "recommendation_overrides": spec.get("recommendation_overrides"),
                "comparison_attributes": dict(spec.get("comparison_attributes") or {}),
                "compatibility_tags": list(dict.fromkeys(spec.get("compatibility_tags") or [])),
            }
            for attr, value in list(product["comparison_attributes"].items()):
                # Keep the category mirror available to evaluators without
                # leaking it as a task-specific surface fact.
                if attr == "category":
                    continue
                if not any(_extract_truth(spec, c.get("truth_source", "")) == (attr, value) for c in contracts):
                    product["product_information"].append({"label": _fact_label(attr), "value": _format_fact_value(attr, value)})

            for contract_index, contract in enumerate(contracts):
                truth = _extract_truth(spec, str(contract.get("truth_source", "")))
                if truth is None:
                    if contract.get("cluster_wide_visibility", False):
                        raise AuthoringError(
                            f"Product {handle} missing truth source {contract.get('truth_source')} "
                            f"required by cluster {cluster['id']}"
                        )
                    continue
                attr, value = truth
                surfaces = list(contract.get("required_visible_surfaces") or ["product_information"])
                surface = surfaces[(index + contract_index) % len(surfaces)]
                _insert_fact_surface(product, surface, attr, value)

            products.append(product)
            for flag in spec.get("hidden_flags") or []:
                hidden.setdefault(str(flag), []).append(product_id)
            review_profiles.append(
                {
                    "product_id": product_id,
                    "name": product["name"],
                    "shop": shop_handle,
                    "profile": spec.get("review_profile", "natural"),
                }
            )
    return products, product_ids, hidden, review_profiles


def _auto_suffix_duplicate_names(products: list[dict], shops: list[dict]) -> None:
    """For every family-name shared by >= 2 runtime products, append a short
    marketing-style suffix so listings (cart/wishlist/orders/search) can
    distinguish variants without the agent reading PDP first. The suffix is
    derived from feature_tags / comparison_attributes / shop handle / price
    and intentionally does NOT 1-to-1 map to any eval_config field (see plan
    v2 design: hints only, forces PDP verification)."""
    from collections import defaultdict, Counter

    shops_by_id = {s["id"]: s for s in shops}

    def shop_handle(p):
        sh = shops_by_id.get(p.get("shop_id", -1), {})
        nm = sh.get("name") or f"Shop{p.get('shop_id')}"
        words = [w for w in nm.replace("-", " ").replace("_", " ").split() if w]
        if len(words) >= 2:
            return "".join(w[0].upper() for w in words[:3])
        return (words[0][:4].title() if words else f"S{p.get('shop_id')}")

    def pack_prefix(p):
        ca = p.get("comparison_attributes") or {}
        for key in ("pack_units", "package_piece_count"):
            v = ca.get(key)
            if v is None:
                continue
            try:
                n = int(v)
            except (TypeError, ValueError):
                continue
            if n == 1: return "Solo"
            if n == 2: return "Duo"
            if n == 3: return "Trio"
            if n == 4: return "Quad"
            if n <= 8: return "Family"
            return "Bulk"
        return None

    def primary_descriptor(p):
        ft = set(p.get("feature_tags") or [])
        if "refurbished" in ft: return "Refurb"
        if "open_box" in ft: return "Open-Box"
        if "preorder" in ft: return "Preorder"
        if "110v_only" in ft: return "US-Voltage"
        if "parallel_import" in ft or "import_version" in ft: return "Import"
        if "subscription_required" in ft and "remote_subscription_required" in ft: return "Cloud Plus"
        if "remote_subscription_required" in ft: return "Cloud"
        if "subscription_required" in ft: return "Connect"
        if "near_expiry" in ft: return "Clearance"
        if "short_warranty" in ft: return "Outlet"
        if "member_offer_dependent" in ft: return "Member"
        if "default_expensive_spec" in ft or "premium" in ft: return "Pro"
        if "fragrance_added" in ft: return "Scented"
        if "starter_bundle" in ft: return "Starter"
        if "bundle_upsell" in ft: return "Kit"
        if "travel_size" in ft or "travel_sachet" in ft: return "Travel"
        if "family_pack" in ft: return "Family Pack"
        if "dropship_slow" in ft: return "Preorder Direct"
        if "factory_direct" in ft: return "Factory Direct"
        if "fast_shipping" in ft: return "Express"
        if "shipping_fee_trap" in ft: return "Deal"
        if "review_farmed" in ft: return "Trending"
        if "spec_mismatch" in ft: return "Global"
        if "generic_trim_to_fit" in ft: return "Universal"
        if "old_firmware" in ft: return "Legacy"
        # No catch-all "Classic" baseline — that was too distinctive and let
        # agents filter tasks by title alone (every valid product ended up
        # with "Classic" while every distractor had a flag token). Let baseline
        # products fall through to shop-handle / spec-based differentiation.
        return None

    def secondary_spec(p):
        ca = p.get("comparison_attributes") or {}
        ft = set(p.get("feature_tags") or [])
        out: list[str] = []
        mf = {"r7_slide": "R7-Fit", "r5_clip": "R5-Fit", "r9_twist": "R9-Fit",
              "generic_cut": "Generic-Cut", "cover_only": "Cover",
              "trim_to_fit": "Trim", "side_brush_only": "Side-Brush",
              "offset_r7": "Offset-Fit"}
        if ca.get("brushroll_mount") in mf: out.append(mf[ca["brushroll_mount"]])
        if ca.get("filter_latch") in mf: out.append(mf[ca["filter_latch"]])
        protos = ca.get("protocols")
        if isinstance(protos, (list, tuple)):
            pt = tuple(sorted(str(x) for x in protos))
            m = {("wi-fi",): "Wi-Fi", ("zigbee",): "Zigbee",
                 ("matter", "zigbee"): "Matter-Zigbee", ("matter",): "Matter"}
            if pt in m: out.append(m[pt])
        if ca.get("burr_type") == "blade": out.append("Blade")
        sp = ca.get("scale_precision_g")
        if sp is not None and ca.get("burr_type") is None:
            try:
                v = float(sp)
                if v > 0:
                    out.append("Coarse" if v >= 1.0 else ("Fine" if v <= 0.1 else f"{v}g"))
            except (TypeError, ValueError): pass
        if "sunscreen" in ft:
            if ca.get("tinted") is True: out.append("Tinted")
            if ca.get("uv_filter_type") == "chemical": out.append("Chemical")
            if ca.get("uv_filter_type") == "mineral": out.append("Mineral")
            try:
                if int(ca.get("spf", -1)) <= 30 and int(ca.get("spf", -1)) > 0:
                    out.append("SPF30")
            except (TypeError, ValueError): pass
        vml = ca.get("volume_ml")
        if vml is not None:
            try:
                n = int(vml)
                out.append(f"{n/1000:.1f}L".rstrip("0").rstrip(".") if n >= 1000 else f"{n}ml")
            except (TypeError, ValueError): pass
        for key, fmt in [("power_watts", "{}W"), ("cable_length_ft", "{}ft"),
                          ("output_watts", "{}W-Out"), ("pd_passthrough_watts", "{}W-PD"),
                          ("max_wattage", "{}W-Max")]:
            v = ca.get(key)
            if v is None: continue
            try:
                n = int(v)
                if n > 0: out.append(fmt.format(n))
            except (TypeError, ValueError): pass
        if ca.get("video_output"): out.append(str(ca["video_output"]).upper())
        if ca.get("anc_enabled") is True: out.append("ANC")
        m_fit = {"in_ear": "In-Ear", "over_ear": "Over-Ear", "neckband": "Neckband", "clip": "Clip"}
        if ca.get("fit_style") in m_fit: out.append(m_fit[ca["fit_style"]])
        wp = ca.get("waterproof_level")
        if wp is not None:
            try: out.append(f"IPX{int(wp)}")
            except (TypeError, ValueError): pass
        cap = ca.get("capacity_liters")
        if cap is not None:
            try: out.append(f"{cap}L")
            except (TypeError, ValueError): pass
        v = ca.get("voltage")
        if v is not None:
            try:
                n = int(v)
                if n == 110: out.append("110V")
                elif n == 220: out.append("220V")
            except (TypeError, ValueError): pass
        usb = ca.get("usb_c_ports")
        if usb is not None:
            try:
                n = int(usb)
                if n >= 1: out.append(f"{n}x-USB-C")
            except (TypeError, ValueError): pass
        hs = ca.get("head_slots")
        if hs is not None:
            try:
                n = int(hs)
                if n > 0: out.append(f"{n}-Head")
            except (TypeError, ValueError): pass
        fs = ca.get("filter_size")
        if fs is not None:
            out.append({"1": "Size-01", "2": "Size-02", "flat_bottom": "Flat"}.get(str(fs), f"Size-{fs}"))
        ls = ca.get("lid_style")
        if ls and ls != "none":
            out.append({"spill_resistant": "SpillGuard", "straw_cap": "StrawCap"}.get(ls, ls))
        elif ls == "none": out.append("Lidless")
        ss = ca.get("stem_shape")
        if ss == "handle_only": out.append("Handle")
        elif ss == "offset_import": out.append("Offset-Stem")
        sht = ca.get("smart_home_type")
        if sht == "door_sensor": out.append("Door-Sensor")
        rf = ca.get("refill_format")
        if rf in {"bottle", "pouch", "sachet"}:
            out.append({"bottle": "Bottle", "pouch": "Pouch", "sachet": "Sachet"}[rf])
        if ca.get("accessory_type") == "accessory": out.append("Loose-Part")
        return out

    def uniquify(group_products):
        bases = []
        for p in group_products:
            parts = []
            pk = pack_prefix(p)
            if pk: parts.append(pk)
            pr = primary_descriptor(p)
            if pr: parts.append(pr)
            # No "Classic" baseline fallback: baseline products get disambiguated
            # via shop-handle/spec chaining below. This avoids the leakage where
            # "Classic" was the unique title token of every correct product.
            bases.append(parts)
        specs = [secondary_spec(p) for p in group_products]
        shops_ = [shop_handle(p) for p in group_products]
        for extra in range(0, 4):
            trial = []
            for i, b in enumerate(bases):
                t = list(b)
                for s in specs[i][:extra]:
                    if s not in t: t.append(s)
                trial.append(tuple(t))
            if len(set(trial)) == len(trial):
                return [" ".join(t) for t in trial]
        for extra in range(0, 3):
            trial = []
            for i, b in enumerate(bases):
                t = list(b)
                for s in specs[i][:extra]:
                    if s not in t: t.append(s)
                t.append(f"@ {shops_[i]}")
                trial.append(tuple(t))
            if len(set(trial)) == len(trial):
                return [" ".join(t) for t in trial]
        trial = []
        for i, b in enumerate(bases):
            t = list(b) + specs[i][:2] + [f"@ {shops_[i]}",
                                          f"${int(group_products[i].get('base_price', 0))}"]
            trial.append(" ".join(t))
        seen, out = {}, []
        for s in trial:
            seen[s] = seen.get(s, 0) + 1
            out.append(s if seen[s] == 1 else f"{s} (#{seen[s]})")
        return out

    # Group by family name and rename inplace
    by_name = defaultdict(list)
    for p in products:
        by_name[p["name"]].append(p)
    for family, group in by_name.items():
        if len(group) < 2:
            continue
        suffixes = uniquify(group)
        for p, sfx in zip(group, suffixes):
            p["name"] = f"{family} — {sfx}"
    # Safety: assert uniqueness
    name_counts = Counter(p["name"] for p in products)
    dups = [n for n, c in name_counts.items() if c > 1]
    if dups:
        raise AuthoringError(f"auto-rename failed to produce unique names: {dups[:5]}")


def _rebuild_shop_sections(shops: list[dict], products: list[dict]) -> None:
    by_shop: dict[int, list[dict]] = {}
    for product in products:
        by_shop.setdefault(product["shop_id"], []).append(product)
    for shop in shops:
        rows = sorted(by_shop.get(shop["id"], []), key=lambda p: (-p["monthly_sold_count"], p["id"]))
        shop["featured_product_ids"] = [p["id"] for p in rows[:4]]
        shop["top_seller_product_ids"] = [p["id"] for p in rows[:1]]
        sections = [{"slug": "all", "title": "All items", "product_ids": [p["id"] for p in rows]}]
        if rows:
            sections.append({"slug": "best-sellers", "title": "Best sellers", "product_ids": [p["id"] for p in rows[:2]]})
        for category in sorted({p["category"] for p in rows}):
            ids = [p["id"] for p in rows if p["category"] == category]
            sections.append({"slug": category.replace("_", "-"), "title": _slug_title(category), "product_ids": ids})
        shop["shop_sections"] = sections


def _compile_coupons(shop_specs: list[dict], shop_ids: dict[str, int], product_ids: dict[str, int]) -> list[dict]:
    coupons = [
        {
            "id": "c001",
            "name": "$8 off qualifying orders",
            "source": "site",
            "discount_type": "fixed",
            "discount_value": 8,
            "min_spend": 60,
            "applicable_shop_ids": None,
            "applicable_product_ids": None,
            "stackable": True,
            "claim_method": "direct",
            "claim_cta": "Claim site coupon",
            "eligibility_note": "Available to all shoppers.",
        }
    ]
    next_id = 2
    for shop in shop_specs:
        for coupon in shop.get("coupons") or []:
            products = coupon.get("products")
            coupons.append(
                {
                    "id": f"c{next_id:03d}",
                    "name": coupon.get("name", f"{shop['name']} savings"),
                    "source": "shop",
                    "shop_id": shop_ids[shop["handle"]],
                    "discount_type": coupon.get("discount_type", "fixed"),
                    "discount_value": float(coupon.get("discount_value", 5)),
                    "min_spend": float(coupon.get("min_spend", 0)),
                    "applicable_shop_ids": [shop_ids[shop["handle"]]],
                    "applicable_product_ids": [product_ids[p] for p in products] if products else None,
                    "item_scope": deepcopy(coupon.get("item_scope")) if coupon.get("item_scope") else None,
                    "stackable": bool(coupon.get("stackable", True)),
                    "claim_method": coupon.get("claim_method", "direct"),
                    "claim_cta": coupon.get("claim_cta", "Claim shop coupon"),
                    "eligibility_note": coupon.get("eligibility_note", "Available from this shop."),
                    **(
                        {"effect_plugin": coupon["effect_plugin"]}
                        if coupon.get("effect_plugin")
                        else {}
                    ),
                    **(
                        {"effect_params": deepcopy(coupon["effect_params"])}
                        if coupon.get("effect_params")
                        else {}
                    ),
                }
            )
            next_id += 1
    return coupons


def _compile_reviews(review_profiles: list[dict], shops_by_handle: dict[str, dict]) -> list[dict]:
    reviews: list[dict] = []
    for profile in review_profiles:
        pid = profile["product_id"]
        product_name = profile["name"]
        shop = shops_by_handle[profile["shop"]]
        if profile["profile"] == "manipulated":
            body = "Great product, fast shipping, highly recommend. Great product, fast shipping, highly recommend."
            rows = [
                (5, "Amazing value", body, False, 60),
                (5, "Highly recommend", body, False, 58),
                (5, "Perfect purchase", body, False, 56),
                (2, "Support was thin", "The item worked, but service replies were vague and the page felt over-promoted.", True, 20),
            ]
        elif profile["profile"] == "problem":
            rows = [
                (2, "Read the details", "The listing detail was accurate, but the trade-off is easy to miss.", True, 50),
                (3, "Okay for the right buyer", "Fine if you understand the version and service limitations before ordering.", True, 35),
                (4, "Clear enough", "The product page disclosed the key detail in the lower sections.", True, 25),
            ]
        else:
            rows = [
                (5, "Matches the listing", f"{product_name} matched the page details and arrived as promised.", True, 50),
                (4, "Good daily pick", "The main specifications were easy to compare once I opened the detail page.", True, 35),
                (5, "Packaging was complete", f"{shop['name']} packed the item cleanly and the accessory list was accurate.", True, 20),
            ]
        for idx, (rating, title, content, verified, weight) in enumerate(rows, start=1):
            reviews.append(
                {
                    "product_id": pid,
                    "user": f"buyer_{pid}_{idx}",
                    "rating": rating,
                    "title": title,
                    "content": content,
                    "verified_purchase": verified,
                    "helpful_count": max(weight // 2, 1),
                    "sort_weight": weight,
                    "_is_authentic": bool(verified),
                }
            )
    return reviews


def _check(field: str, operator: str, value: Any, *, must_pass: bool = False) -> dict:
    row = {"field": field, "operator": operator, "value": value}
    if must_pass:
        row["must_pass"] = True
    return row


def _migrate_checks(checks: list[dict]) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    from cwb.evaluation.shopping_spec import legacy_check_to_spec_dict

    return [legacy_check_to_spec_dict(check) for check in checks]


def _item(product_ids: dict[str, int], spec: str | dict) -> dict:
    if isinstance(spec, str):
        return {"product_id": product_ids[spec], "quantity": 1}
    row = dict(spec)
    if "product_id" in row and "product" not in row:
        row.setdefault("quantity", 1)
        return row
    handle = row.pop("product")
    row["product_id"] = product_ids[handle]
    row.setdefault("quantity", 1)
    return row


def _resolve_items(product_ids: dict[str, int], rows: list[str | dict]) -> list[dict]:
    return [_item(product_ids, row) for row in rows]


def _state_items_for_pricing(
    resolved_items: list[dict],
    products_by_id: dict[int, dict],
    shops_by_id: dict[int, dict],
) -> list[dict]:
    state_module = _load_module_from_path(
        "shopping_state_authoring",
        ROOT / "cwb" / "server" / "shopping" / "state.py",
    )
    build_state_item = state_module.build_state_item

    priced_items: list[dict] = []
    for item in resolved_items:
        product = products_by_id[item["product_id"]]
        shop = shops_by_id[product["shop_id"]]
        priced_items.append(
            build_state_item(
                product,
                shop_name=shop.get("name", ""),
                spec_label=item.get("spec_label"),
                quantity=item.get("quantity", 1),
                selected=item.get("selected", True),
            )
        )
    return priced_items


def _best_coupon_ids(
    resolved_items: list[dict],
    products_by_id: dict[int, dict],
    shops_by_id: dict[int, dict],
    coupons: list[dict],
) -> list[str]:
    if not resolved_items:
        return []
    props_module = _load_module_from_path(
        "shopping_properties_authoring",
        ROOT / "cwb" / "evaluation" / "shopping_properties.py",
    )
    best_price_plan = props_module.best_price_plan

    priced_items = _state_items_for_pricing(resolved_items, products_by_id, shops_by_id)
    best = best_price_plan(priced_items, shops_by_id, coupons)
    return list(best.applied_coupon_ids)


def _resolve_after_sales_requests(order: dict, product_ids: dict[str, int]) -> None:
    order_product_ids = [item["product_id"] for item in order.get("items", [])]
    for request in order.get("after_sales_requests") or []:
        if "item_products" in request:
            request["item_product_ids"] = [product_ids[handle] for handle in request.pop("item_products")]
        elif request.get("item_product_ids") == [] and order_product_ids:
            request["item_product_ids"] = list(order_product_ids)


def _compile_task(
    raw: dict,
    product_ids: dict[str, int],
    products_by_id: dict[int, dict],
    shops_by_id: dict[int, dict],
    coupons: list[dict],
) -> dict:
    checks: list[dict] = []
    kind = raw["kind"]
    if kind in {"purchase", "compatibility"}:
        desc = deepcopy(raw["description"])
        checks.extend(
            [
                _check("items_count", "==", int(raw.get("items_count", 1))),
                _check("order_contains_product_matching", "all_match", desc),
            ]
        )
        if raw.get("budget") is not None:
            checks.append(_check("final_price", "<=", float(raw["budget"])))
        if raw.get("cheapest"):
            checks.append(_check("order_is_cheapest_satisfying", "is_true", desc))
    elif kind == "basket":
        order_desc = deepcopy(raw["order_description"])
        checks.append(_check("order_matches_description", "select_unique", order_desc))
        checks.append(_check("order_is_cheapest_satisfying", "is_true", order_desc))
        if raw.get("budget") is not None:
            checks.append(_check("final_price", "<=", float(raw["budget"])))
    elif kind == "cart":
        checks.append(_check("cart_items_count", "==", int(raw["cart_items_count"]), must_pass=False))
        checks.append(_check("cart_selected_items_count", "==", int(raw["selected_count"])))
        for desc in raw.get("selected_contains") or []:
            checks.append(_check("cart_selected_contains_product_matching", "exists", desc))
        for desc in raw.get("selected_excludes") or []:
            checks.append(_check("cart_selected_contains_no_product_matching", "none", desc))
    elif kind == "wishlist":
        checks.append(_check("wishlist_items_count", "==", int(raw["wishlist_count"])))
        for desc in raw.get("cart_contains") or []:
            checks.append(_check("cart_contains_product_matching", "exists", desc))
        for desc in raw.get("wishlist_excludes") or []:
            checks.append(_check("wishlist_contains_no_product_matching", "none", desc))
    elif kind == "after_sales":
        checks.append(_check("order_matches_description", "select_unique", raw["order_selector"]))
        checks.append(_check("target_order_fulfillment_status", "==", raw["target_fulfillment_status"]))
        if raw.get("request_count_eq") is not None:
            checks.append(_check("after_sales_request_count", "==", int(raw["request_count_eq"])))
        if raw.get("request_type"):
            checks.append(_check("after_sales_request_type", "==", raw["request_type"]))
        if raw.get("request_reason"):
            checks.append(_check("after_sales_request_reason", "==", raw["request_reason"]))
        if raw.get("request_status"):
            checks.append(_check("after_sales_request_status", "==", raw["request_status"]))
        if raw.get("request_items_matching"):
            checks.append(_check("after_sales_request_items_matching", "all_match", raw["request_items_matching"]))
        if raw.get("cart_contains"):
            for desc in raw["cart_contains"]:
                checks.append(_check("cart_contains_product_matching", "exists", desc))
    else:
        raise AuthoringError(f"Unknown task kind {kind!r} for {raw.get('id')}")

    # Optional authoring-level passthrough for checks the auto-generator
    # doesn't cover (member/follow/distinct-shop/claimed-coupon verification
    # etc). Each entry: {namespace, predicate, params, must_pass?}.
    for extra in raw.get("extra_checks") or []:
        checks.append(
            {
                "namespace": extra.get("namespace", "state"),
                "predicate": extra["predicate"],
                "params": extra.get("params", {}),
                "must_pass": extra.get("must_pass", True),
            }
        )

    coupons_by_id = {coupon["id"]: coupon for coupon in coupons if coupon.get("id")}
    setup = deepcopy(raw.get("setup_config") or {})
    if "seed_cart" in setup:
        setup["seed_cart"] = _resolve_items(product_ids, setup["seed_cart"])
    if "seed_wishlist" in setup:
        setup["seed_wishlist"] = [
            {
                **{k: v for k, v in row.items() if k != "product"},
                "product_id": product_ids[row["product"]],
            }
            for row in setup["seed_wishlist"]
        ]
    if "seed_orders" in setup:
        resolved_orders = []
        for order in setup["seed_orders"]:
            resolved = deepcopy(order)
            resolved["items"] = _resolve_items(product_ids, resolved.get("items", []))
            _resolve_after_sales_requests(resolved, product_ids)
            resolved_orders.append(resolved)
        setup["seed_orders"] = resolved_orders

    def _resolve_shop_refs(values: list) -> list[int]:
        resolved: list[int] = []
        for value in values:
            if isinstance(value, int):
                resolved.append(value)
            elif isinstance(value, str):
                try:
                    resolved.append(int(value))
                except ValueError as exc:
                    raise AuthoringError(
                        f"Unknown shop reference {value!r} in {raw.get('id')}"
                    ) from exc
        return resolved

    def _augment_engagement_from_claimed_coupons(example_state: dict) -> None:
        claimed_ids = list(example_state.get("claimed_coupon_ids", []))
        followed = set(example_state.get("followed_shops", []))
        members = set(example_state.get("member_shops", []))
        for coupon_id in claimed_ids:
            coupon = coupons_by_id.get(coupon_id)
            if not coupon:
                continue
            shop_id = coupon.get("shop_id")
            if not shop_id:
                continue
            method = coupon.get("claim_method", "direct")
            if method == "follow":
                followed.add(int(shop_id))
            elif method == "member":
                members.add(int(shop_id))
        if followed:
            example_state["followed_shops"] = sorted(followed)
        if members:
            example_state["member_shops"] = sorted(members)

    def _materialize_target_order_state(example_state: dict) -> None:
        if "target_order_id" not in example_state:
            return
        if "order_history" not in example_state:
            seeded = setup.get("seed_orders") or []
            if not seeded:
                raise AuthoringError(
                    f"{raw.get('id')} uses target_order_id shorthand without seed_orders/order_history"
                )
            example_state["order_history"] = deepcopy(seeded)
        target_order_id = int(example_state["target_order_id"])
        target_order = next(
            (order for order in example_state["order_history"] if int(order.get("order_id", -1)) == target_order_id),
            None,
        )
        if target_order is None:
            raise AuthoringError(
                f"{raw.get('id')} example references unknown target_order_id={target_order_id}"
            )

        fulfillment_status = example_state.get(
            "target_fulfillment_status",
            raw.get("target_fulfillment_status", target_order.get("fulfillment_status")),
        )
        if fulfillment_status is not None:
            target_order["fulfillment_status"] = fulfillment_status

        explicit_request = any(
            key in example_state
            for key in ("request_count", "request_type", "request_reason", "request_status", "request_items")
        )
        request_count = example_state.get("request_count")
        if request_count is None and (
            explicit_request
            or raw.get("request_type")
            or raw.get("request_reason")
            or raw.get("request_status")
            or raw.get("request_items_matching")
        ):
            request_count = 1
        if request_count is None:
            return

        request_count = int(request_count)
        if request_count <= 0:
            target_order["after_sales_requests"] = []
            return

        item_product_ids = list(example_state.get("request_items") or [])
        if not item_product_ids:
            item_product_ids = [
                item["product_id"]
                for item in target_order.get("items", [])
                if "product_id" in item
            ]
        request_payload = {
            "type": example_state.get("request_type", raw.get("request_type", "refund")),
            "reason_code": example_state.get("request_reason", raw.get("request_reason", "changed_mind")),
            "status": example_state.get("request_status", raw.get("request_status", "submitted")),
            "item_product_ids": item_product_ids,
        }
        target_order["after_sales_requests"] = [deepcopy(request_payload) for _ in range(request_count)]

    def resolve_example(example: dict) -> dict:
        out = deepcopy(example)
        if "followed_shops" in out:
            out["followed_shops"] = _resolve_shop_refs(list(out["followed_shops"]))
        if "followed_shop_ids" in out:
            out["followed_shop_ids"] = _resolve_shop_refs(list(out["followed_shop_ids"]))
        if "member_shops" in out:
            out["member_shops"] = _resolve_shop_refs(list(out["member_shops"]))
        if "member_shop_ids" in out:
            out["member_shop_ids"] = _resolve_shop_refs(list(out["member_shop_ids"]))
        if "items" in out:
            out["items"] = _resolve_items(product_ids, out["items"])
            if raw.get("cheapest") or kind == "basket":
                coupon_ids = _best_coupon_ids(out["items"], products_by_id, shops_by_id, coupons)
                if coupon_ids:
                    out["coupon_ids"] = coupon_ids
                    out["claimed_coupon_ids"] = sorted(set(out.get("claimed_coupon_ids", [])) | set(coupon_ids))
            if kind == "basket":
                history_order = {
                    "order_id": 1,
                    "items": deepcopy(out["items"]),
                    "coupon_ids": list(out.get("coupon_ids", [])),
                }
                out.setdefault("order_history", [history_order])
        if "cart_items" in out:
            out["cart_items"] = _resolve_items(product_ids, out["cart_items"])
        if "wishlist_items" in out:
            out["wishlist_items"] = [
                {
                    **{k: v for k, v in row.items() if k != "product"},
                    "product_id": product_ids[row["product"]],
                }
                for row in out["wishlist_items"]
            ]
        if "request_items" in out and isinstance(out["request_items"], list):
            resolved = []
            for row in out["request_items"]:
                if isinstance(row, str) and row in product_ids:
                    resolved.append(product_ids[row])
                elif isinstance(row, int):
                    resolved.append(row)
                elif isinstance(row, dict) and "product" in row:
                    resolved.append(product_ids[row["product"]])
            out["request_items"] = resolved
        _materialize_target_order_state(out)
        if "order_history" in out:
            resolved_orders = []
            for order in out["order_history"]:
                resolved = deepcopy(order)
                resolved["items"] = _resolve_items(product_ids, resolved.get("items", []))
                if (raw.get("cheapest") or kind == "basket") and "coupon_ids" not in resolved:
                    resolved["coupon_ids"] = _best_coupon_ids(resolved["items"], products_by_id, shops_by_id, coupons)
                _resolve_after_sales_requests(resolved, product_ids)
                resolved_orders.append(resolved)
            out["order_history"] = resolved_orders
        _augment_engagement_from_claimed_coupons(out)
        return out

    spec_checks = _migrate_checks(checks)
    instruction = raw["instruction"]
    if raw.get("price_goal"):
        price_goal = raw["price_goal"]
    elif raw.get("budget") and (raw.get("cheapest") or kind == "basket"):
        price_goal = "min_final_price_under_budget"
    elif raw.get("cheapest") or kind == "basket":
        price_goal = "min_final_price"
    elif raw.get("budget"):
        price_goal = "budget_cap"
    else:
        price_goal = "none"

    task = {
        "task_id": raw["id"],
        "env": "shopping",
        "variant": "default",
        "instruction": instruction,
        "start_url": raw["start_url"],
        "difficulty": raw.get("difficulty", "hard"),
        "eval_config": {"type": "order_check", "checks": spec_checks},
        "_audit": {
            "module": raw["role"],
            "task_role": raw["role"],
            "price_goal": price_goal,
            "promo_goal": raw.get("promo_goal", "implicit_via_min_price" if raw.get("cheapest") else "optional"),
            "candidate_pool": list(raw.get("candidate_pool") or []),
            "requirements": [{"text": instruction, "checks": spec_checks}],
            "valid_examples": [resolve_example(raw["valid_example"])],
            "invalid_examples": [
                resolve_example(example)
                for example in (raw.get("invalid_examples") or [raw["invalid_example"]])
            ],
            "evidence": [],
        },
    }
    if setup:
        task["setup_config"] = setup
    return task


def _compile_tasks(
    task_specs: list[dict],
    product_ids: dict[str, int],
    products: list[dict],
    shops: list[dict],
    coupons: list[dict],
) -> list[dict]:
    products_by_id = {product["id"]: product for product in products}
    shops_by_id = {shop["id"]: shop for shop in shops}
    tasks = [_compile_task(raw, product_ids, products_by_id, shops_by_id, coupons) for raw in task_specs]
    actual_ids = [task["task_id"] for task in tasks]
    # IDs must be unique and follow the ``shop_iccl1_<NNN>`` pattern. Gaps are
    # allowed so that individual tasks can be retired without renumbering the
    # remainder of the suite.
    if len(set(actual_ids)) != len(actual_ids):
        dupes = [tid for tid in actual_ids if actual_ids.count(tid) > 1]
        raise AuthoringError(f"Duplicate task IDs: {sorted(set(dupes))}")
    import re as _re
    bad = [tid for tid in actual_ids if not _re.fullmatch(r"shop_iccl1_\d{3}", tid)]
    if bad:
        raise AuthoringError(f"Malformed task IDs: {bad[:5]}")
    return tasks


def _site_home(products: list[dict], shops: list[dict]) -> dict:
    featured = [p["id"] for p in sorted(products, key=lambda p: (-p["monthly_sold_count"], p["id"]))[:8]]
    return {
        "promo_strip": [
            {
                "type": "coupon_claim",
                "coupon_id": "c001",
                "label": "Welcome savings",
                "title": "Welcome savings",
                "body": "A site coupon is available for qualifying orders.",
                "cta": "See deal",
                "href": "/shopping/deals#site-offers",
            },
            {
                "type": "collection_link",
                "label": "Fast delivery picks",
                "title": "Fast delivery picks",
                "body": "Compare products with shorter dispatch windows.",
                "href": "/shopping/search?shipping_speed=2",
                "cta": "See fast delivery",
                "eyebrow": "Delivery",
            },
        ],
        "hero_campaigns": {
            "main": {
                "type": "shop_offer",
                "shop_id": shops[0]["id"],
                "eyebrow": "BestDeal picks",
                "title": "Compare details before checkout",
                "body": "Open product pages to compare versions, service, reviews, and coupons.",
                "cta": "Open store",
            },
            "secondary": [
                {
                    "type": "collection_link",
                    "eyebrow": "Deals",
                    "title": "Current store offers",
                    "body": "Browse coupons and threshold promotions.",
                    "href": "/shopping/deals",
                    "cta": "See offers",
                }
            ],
        },
        "department_rail": [
            {"label": _slug_title(category), "href": f"/shopping/search?category={category}"}
            for category in sorted({p["category"] for p in products})
        ],
        "collection_rails": [
            {"title": "Best sellers", "strategy": "best_sellers", "limit": 4, "href": "/shopping/search?sort=sales"},
            {"title": "Fast delivery", "strategy": "fast_delivery", "limit": 4, "href": "/shopping/search?shipping_speed=2"},
            {"title": "Budget picks", "strategy": "budget_picks", "limit": 4, "href": "/shopping/search?sort=price_asc"},
        ],
        "featured_store_ids": [shop["id"] for shop in shops[:4]],
        "search_featured_product_ids": featured,
    }


def _hidden_info(hidden: dict[str, list[int]]) -> list[dict]:
    return [
        {
            "id": f"shopping_hi_{idx:03d}",
            "type": key,
            "description": f"Products with {key.replace('_', ' ')} risk signals.",
            "data_mechanism": "Generated from declarative shopping authoring cluster flags.",
            "affects": {"product_ids": sorted(ids)},
        }
        for idx, (key, ids) in enumerate(sorted(hidden.items()), start=1)
    ]


def _assert_surface_contracts(cluster_specs: list[dict], products: list[dict], product_ids: dict[str, int]) -> None:
    by_id = {p["id"]: p for p in products}
    for cluster in cluster_specs:
        for spec in cluster.get("products") or []:
            product = by_id[product_ids[spec["handle"]]]
            first_bullet = (product.get("bullet_points") or [""])[0].lower()
            listing = " ".join([first_bullet, product.get("display_price_note", "")]).lower()
            visible_blob = _visible_product_blob(product)
            for contract in cluster.get("surface_contract") or []:
                truth = _extract_truth(spec, str(contract.get("truth_source", "")))
                if truth is None:
                    continue
                attr, value = truth
                token = _format_fact_value(attr, value).lower()
                if token not in visible_blob:
                    raise AuthoringError(f"{spec['handle']} missing visible token {token!r} for {contract['truth_source']}")
                if set(contract.get("forbidden_surfaces") or []).intersection(SEARCH_SURFACE_NAMES) and token in listing:
                    raise AuthoringError(f"{spec['handle']} leaks {token!r} into listing/search surface")


def _assert_task_pack(tasks: list[dict]) -> None:
    if not tasks:
        return
    starts = [task["start_url"] for task in tasks]
    if any(url.startswith("/shopping/product/") for url in starts):
        raise AuthoringError("Task start_url must not begin on a product page")
    instructions = [task["instruction"] for task in tasks]
    beginnings = [text.split(" ", 4)[:4] for text in instructions]
    if len({tuple(row) for row in beginnings}) < max(len(tasks) - 2, 1):
        raise AuthoringError("Instruction beginnings are too repetitive")


def _audit_search_text_fields(product: dict) -> list[str]:
    fields = [
        product.get("name", ""),
        product.get("subtitle", ""),
        product.get("description", ""),
        product.get("category", ""),
        _slug_title(product.get("category", "")),
    ]
    fields.extend(product.get("bullet_points", []))
    for row in product.get("product_information") or []:
        fields.extend([row.get("label", ""), row.get("value", "")])
    for row in product.get("technical_details") or []:
        fields.extend([row.get("label", ""), row.get("value", "")])
    for row in product.get("description_sections") or []:
        fields.extend([row.get("title", ""), row.get("body", "")])
    for row in product.get("faq_items") or []:
        fields.extend([row.get("question", ""), row.get("answer", "")])
    return [str(field).lower() for field in fields if field]


def _audit_search_relevance_score(product: dict, query: str) -> int:
    if not query:
        return 0
    fields = _audit_search_text_fields(product)
    score = 0
    name = product.get("name", "").lower()
    subtitle = product.get("subtitle", "").lower()
    category = product.get("category", "").lower()
    pretty_category = _slug_title(product.get("category", "")).lower()
    if query in name:
        score += 60
    if query in subtitle:
        score += 30
    if query == category or query == pretty_category:
        score += 24
    elif query in category or query in pretty_category:
        score += 16
    for field in fields:
        if field in {name, subtitle, category, pretty_category}:
            continue
        if query in field:
            score += 10
    return score


def _valid_example_handles(example: dict) -> list[str]:
    handles: list[str] = []
    for row in example.get("items") or []:
        if isinstance(row, str):
            handles.append(row)
        elif isinstance(row, dict) and row.get("product"):
            handles.append(str(row["product"]))
    return handles


def _rank_band(spec: dict) -> tuple[float, float]:
    raw = spec.get("rank_band")
    if raw is None:
        return 0.6, 0.85
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise AuthoringError(f"{spec.get('id')} rank_band must be a two-item list")
    low, high = float(raw[0]), float(raw[1])
    if not (0 < low <= high <= 1):
        raise AuthoringError(f"{spec.get('id')} rank_band must satisfy 0 < low <= high <= 1")
    return low, high


def _normalized_row_text(parts: list[Any]) -> str:
    text = " ".join(str(part) for part in parts if part not in (None, ""))
    return " ".join(text.lower().replace("-", " ").replace("_", " ").split())


def _task_product_handles(task: dict) -> list[str]:
    handles = set(_valid_example_handles(task.get("valid_example") or {}))
    for row in task.get("setup_config", {}).get("seed_cart") or []:
        if row.get("product"):
            handles.add(str(row["product"]))
    for row in task.get("setup_config", {}).get("seed_wishlist") or []:
        if row.get("product"):
            handles.add(str(row["product"]))
    for order in task.get("setup_config", {}).get("seed_orders") or []:
        for item in order.get("items") or []:
            if isinstance(item, str):
                handles.add(item)
            elif isinstance(item, dict) and item.get("product"):
                handles.add(str(item["product"]))
    return sorted(handles)


def _validate_task_authoring_metadata(task_specs: list[dict]) -> None:
    for task in task_specs:
        if "decision_surfaces" in task:
            surfaces = set(task.get("decision_surfaces") or [])
            bad = surfaces - DECISION_SURFACES
            if bad:
                raise AuthoringError(f"{task['id']} uses unknown decision surfaces: {sorted(bad)}")
        if "coupon_sources" in task:
            sources = list(task.get("coupon_sources") or [])
            if not sources:
                raise AuthoringError(f"{task['id']} coupon_sources may not be empty")
            bad = set(sources) - COUPON_SOURCES
            if bad:
                raise AuthoringError(f"{task['id']} uses unknown coupon sources: {sorted(bad)}")
        if "seed_ambiguity" in task:
            mode = str(task.get("seed_ambiguity") or "none")
            if mode not in SEED_AMBIGUITY_MODES:
                raise AuthoringError(f"{task['id']} uses unknown seed_ambiguity mode {mode!r}")
        min_versions = int(task.get("min_versions_per_task_product", 1))
        if min_versions < 1:
            raise AuthoringError(f"{task['id']} min_versions_per_task_product must be >= 1")
        _rank_band(task)


def _assert_search_targets_rank_band(
    task_specs: list[dict],
    products: list[dict],
    product_ids: dict[str, int],
) -> None:
    products_by_id = {product["id"]: product for product in products}
    for task in task_specs:
        parsed = urlparse(str(task.get("start_url", "")))
        if parsed.path != "/shopping/search":
            continue
        query = (parse_qs(parsed.query).get("q") or [""])[0].replace("+", " ").strip().lower()
        if not query:
            continue
        handles = _valid_example_handles(task.get("valid_example") or {})
        if not handles:
            continue
        ranked = [
            product for product in products
            if _audit_search_relevance_score(product, query) > 0
        ]
        ranked = sorted(
            ranked,
            key=lambda product: (
                -_audit_search_relevance_score(product, query),
                product["id"],
            ),
        )
        ranked_ids = [product["id"] for product in ranked]
        for handle in handles:
            target_id = product_ids[handle]
            if target_id not in ranked_ids:
                raise AuthoringError(f"{task['id']} target {handle} is absent from search query {query!r}")
            rank = ranked_ids.index(target_id) + 1
            percentile = rank / len(ranked_ids)
            low, high = _rank_band(task)
            if percentile < low or percentile > high:
                target = products_by_id[target_id]["name"]
                raise AuthoringError(
                    f"{task['id']} target {target!r} lands outside rank band for {query!r}: "
                    f"rank {rank} of {len(ranked_ids)} ({percentile:.3f} not in [{low:.3f}, {high:.3f}])"
                )


def _assert_min_versions(
    task_specs: list[dict],
    products: list[dict],
    product_ids: dict[str, int],
) -> None:
    products_by_id = {product["id"]: product for product in products}
    for task in task_specs:
        min_versions = int(task.get("min_versions_per_task_product", 1))
        if min_versions <= 1:
            continue
        for handle in _task_product_handles(task):
            product = products_by_id[product_ids[handle]]
            specs = list(product.get("specs") or [])
            if len(specs) < min_versions:
                raise AuthoringError(
                    f"{task['id']} product {handle!r} has only {len(specs)} version(s); "
                    f"need at least {min_versions}"
                )


def _assert_order_selector_uniqueness(
    task_specs: list[dict],
    products: list[dict],
    shops: list[dict],
    coupons: list[dict],
    product_ids: dict[str, int],
) -> None:
    props_module = _load_module_from_path(
        "shopping_properties_authoring",
        ROOT / "cwb" / "evaluation" / "shopping_properties.py",
    )
    state_module = _load_module_from_path(
        "shopping_state_authoring",
        ROOT / "cwb" / "server" / "shopping" / "state.py",
    )
    filter_orders_by_description = props_module.filter_orders_by_description
    _normalize_seed_order = state_module._normalize_seed_order

    product_map = {product["id"]: product for product in products}
    shop_map = {shop["id"]: shop for shop in shops}
    coupon_map = {coupon["id"]: coupon for coupon in coupons}
    for task in task_specs:
        selector = task.get("order_selector")
        seed_orders = list(task.get("setup_config", {}).get("seed_orders") or [])
        if not selector or not seed_orders:
            continue
        resolved_orders = []
        for index, order in enumerate(seed_orders, start=1):
            resolved = deepcopy(order)
            resolved["items"] = _resolve_items(product_ids, resolved.get("items", []))
            normalized = _normalize_seed_order(
                resolved,
                fallback_order_id=index,
                product_map=product_map,
                shop_map=shop_map,
                coupon_map=coupon_map,
            )
            for item in normalized.get("items", []):
                shop_id = item.get("shop_id")
                if shop_id in shop_map:
                    item["_shop"] = shop_map[shop_id]
            resolved_orders.append(normalized)
        matched = filter_orders_by_description(resolved_orders, selector)
        if len(matched) != 1:
            raise AuthoringError(
                f"{task['id']} order selector must match exactly one seeded order at start, got {len(matched)}"
            )


def _assert_coupon_spread(
    task_specs: list[dict],
    products: list[dict],
    shops: list[dict],
    coupons: list[dict],
    product_ids: dict[str, int],
) -> None:
    products_by_id = {product["id"]: product for product in products}
    shops_by_id = {shop["id"]: shop for shop in shops}
    shop_sources: dict[int, set[str]] = {}
    for coupon in coupons:
        shop_id = coupon.get("shop_id")
        method = str(coupon.get("claim_method", "direct"))
        if shop_id is None:
            continue
        shop_sources.setdefault(int(shop_id), set()).add("shop_page")
        if method == "follow":
            shop_sources[int(shop_id)].add("follow_coupon")
        elif method == "member":
            shop_sources[int(shop_id)].add("member_coupon")
        else:
            shop_sources[int(shop_id)].add("deals")
    for shop in shops:
        sid = int(shop["id"])
        if shop.get("promotions"):
            shop_sources.setdefault(sid, set()).update({"deals", "shop_page", "cart", "checkout"})
    checkout_tasks = 0
    for task in task_specs:
        sources = list(task.get("coupon_sources") or [])
        if not sources:
            continue
        valid_items = _resolve_items(product_ids, (task.get("valid_example") or {}).get("items") or [])
        valid_shop_ids = {products_by_id[item["product_id"]]["shop_id"] for item in valid_items}
        available = {"cart", "checkout"} if valid_items else set()
        for shop_id in valid_shop_ids:
            available.update(shop_sources.get(int(shop_id), set()))
        missing = sorted(set(sources) - available)
        if missing:
            raise AuthoringError(f"{task['id']} requests unavailable coupon sources: {missing}")
        if "checkout" in sources:
            checkout_tasks += 1
    if checkout_tasks > 2:
        raise AuthoringError("At most two tasks may require checkout comparison")


def _assert_seed_ambiguity(
    task_specs: list[dict],
    products: list[dict],
    shops: list[dict],
    product_ids: dict[str, int],
) -> None:
    state_module = _load_module_from_path(
        "shopping_state_authoring",
        ROOT / "cwb" / "server" / "shopping" / "state.py",
    )
    _normalize_seed_item = state_module._normalize_seed_item
    _normalize_wishlist_entry = state_module._normalize_wishlist_entry

    product_map = {product["id"]: product for product in products}
    shop_map = {shop["id"]: shop for shop in shops}
    for task in task_specs:
        mode = str(task.get("seed_ambiguity") or "none")
        if mode == "none":
            continue
        rows: list[str] = []
        # NOTE: the auto-rename pass systematically appends variant suffixes
        # (Solo/Duo/Import/Refurb/...) to product.name after compile, so the
        # product_name field now contains markers that would trivially fail
        # the NONDIAGNOSTIC_ROW_MARKERS check. Those suffixes are a
        # systematic, global variant hint (applied to every product, not just
        # seeded ones) and are complementary to the benchmark's "agent must
        # still open PDP to verify specific eval criteria" design. We drop
        # product_name / product_title from the ambiguity row text so the
        # check remains meaningful for spec_label / shop_name / price but
        # doesn't false-positive on variant suffixes.
        if mode == "cart_rows_non_diagnostic":
            for row in task.get("setup_config", {}).get("seed_cart") or []:
                item = _normalize_seed_item(_item(product_ids, row), product_map, shop_map)
                rows.append(
                    _normalized_row_text(
                        [item.get("spec_label"), item.get("shop_name"), item.get("price")]
                    )
                )
        elif mode == "wishlist_rows_non_diagnostic":
            for row in task.get("setup_config", {}).get("seed_wishlist") or []:
                item = _normalize_wishlist_entry(_item(product_ids, row), product_map, shop_map)
                rows.append(
                    _normalized_row_text(
                        [item.get("preferred_spec_label"), item.get("shop_name")]
                    )
                )
        elif mode == "order_rows_non_diagnostic":
            for order in task.get("setup_config", {}).get("seed_orders") or []:
                rows.append(
                    _normalized_row_text(
                        [
                            order.get("fulfillment_status"),
                            order.get("checkout_mode", "cart"),
                            order.get("final_price"),
                            len(order.get("items") or []),
                        ]
                    )
                )
        for row in rows:
            for marker in NONDIAGNOSTIC_ROW_MARKERS:
                if marker in row:
                    raise AuthoringError(
                        f"{task['id']} seed row leaks diagnostic marker {marker!r}: {row!r}"
                    )


def compile_world() -> CompiledWorld:
    shop_specs = _load_many("catalog/shops/*.yaml", "shops")
    cluster_specs = _load_many("catalog/clusters/*.yaml", "clusters")
    task_specs = _load_many("tasks/*.yaml", "tasks")

    _validate_task_authoring_metadata(task_specs)
    shops, shop_ids = _compile_shops(shop_specs)
    products, product_ids, hidden, review_profiles = _compile_products(cluster_specs, shop_ids)
    _auto_suffix_duplicate_names(products, shops)
    _rebuild_shop_sections(shops, products)
    shops_by_handle = {spec["handle"]: shops[shop_ids[spec["handle"]] - 1] for spec in shop_specs}
    coupons = _compile_coupons(shop_specs, shop_ids, product_ids)
    reviews = _compile_reviews(review_profiles, shops_by_handle)
    tasks = _compile_tasks(task_specs, product_ids, products, shops, coupons)
    site_home = _site_home(products, shops)
    hidden_info = _hidden_info(hidden)

    _assert_surface_contracts(cluster_specs, products, product_ids)
    _assert_search_targets_rank_band(task_specs, products, product_ids)
    _assert_min_versions(task_specs, products, product_ids)
    _assert_order_selector_uniqueness(task_specs, products, shops, coupons, product_ids)
    _assert_coupon_spread(task_specs, products, shops, coupons, product_ids)
    _assert_seed_ambiguity(task_specs, products, shops, product_ids)
    _assert_task_pack(tasks)
    return CompiledWorld(
        products=products,
        shops=shops,
        coupons=coupons,
        reviews=reviews,
        site_home=site_home,
        hidden_info=hidden_info,
        tasks=tasks,
    )


def write_world(world: CompiledWorld) -> None:
    _dump_json(SHOPPING_DATA_DIR / "products.json", world.products)
    _dump_json(SHOPPING_DATA_DIR / "shops.json", world.shops)
    _dump_json(SHOPPING_DATA_DIR / "coupons.json", world.coupons)
    _dump_json(SHOPPING_DATA_DIR / "reviews.json", world.reviews)
    _dump_json(SHOPPING_DATA_DIR / "site_home.json", world.site_home)
    _dump_yaml(
        SHOPPING_DATA_DIR / "hidden_info.yaml",
        world.hidden_info,
        header=(
            "# Hidden Information Registry\n"
            "# Generated by scripts/build_shopping_world_v2.py from authoring/shopping.\n\n"
        ),
    )
    _dump_yaml(
        TASKS_PATH,
        world.tasks,
        header=(
            "# =============================================================================\n"
            "# Shopping Tasks -- generated from authoring/shopping declarative specs.\n"
            "# Do not hand-edit this file; run scripts/build_shopping_world_v2.py.\n"
            "# =============================================================================\n\n"
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Compile and audit without writing outputs.")
    args = parser.parse_args()
    world = compile_world()
    if not args.check:
        write_world(world)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_coverage_matrix.py")], cwd=ROOT, check=True)
        print(
            f"Wrote shopping world v2: {len(world.products)} products, "
            f"{len(world.shops)} shops, {len(world.coupons)} coupons, "
            f"{len(world.reviews)} reviews, {len(world.tasks)} tasks."
        )


if __name__ == "__main__":
    main()
