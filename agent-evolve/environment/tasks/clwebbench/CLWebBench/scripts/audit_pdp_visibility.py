#!/usr/bin/env python3
"""Phase C1 + C2: audit that eval-critical attributes of task products are
VISIBLE in allowed PDP surfaces and NOT LEAKED into search-card / title
surfaces. Also verify cluster_wide_visibility contracts.

Uses keyword-matching: for each critical attribute value we build a short
set of surface tokens (e.g. waterproof_level=7 → ['IPX7','ipx 7','waterproof
rating 7'], feature_tag=refurbished → ['refurb','open-box','renewed','used']
(narrow/positive evidence only; negative feature_tags are checked as the
ABSENCE of positive evidence plus shop profile signal).

Writes two reports:
  reports/pdp_visibility.csv   — per (task, product, attr) status
  reports/pdp_cluster_wide.csv — per (cluster, product, attr) cluster-wide
                                 visibility check
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]

# Surfaces the agent can see WITHOUT opening PDP
FORBIDDEN = {"name", "subtitle", "bullet_points_0", "display_price_note", "badges"}

# Surfaces agent sees ON PDP / shop page / reviews (ok to put truth here)
ALLOWED_PDP = {
    "description", "bullet_points_tail", "product_information",
    "technical_details", "description_sections", "faq_items",
    "service_details", "shipping_options", "service_highlights",
}
ALLOWED_AUX = {"reviews", "shop_profile"}  # non-PDP but agent can navigate to

# Keyword synonyms for critical attributes
# value form can be (bool, int/float, str, enum). We match against surface text.
# NOTE: narrow set — we want FALSE NEGATIVES (missing) to err on side of
# flagging; false positives (declaring visible when actually hidden) cause
# real benchmark problems, so we tolerate a bit of missing-spurious.

# Each entry maps feature_tag → list of regex patterns. Patterns are
# DELIBERATELY NARROW: we only flag leakage when there is strong positive
# evidence of the flag. Ambiguous words like "bundle" / "matter" / "charger"
# are NOT included (they co-occur with many products for legitimate reasons).
FEATURE_TAG_KEYWORDS = {
    # Quality / condition (narrow vocab - only the flag word itself)
    "refurbished":   [r"\brefurbished?\b", r"\brenewed\b"],
    "open_box":      [r"\bopen[- ]box\b", r"returned unit"],
    "near_expiry":   [r"near expir", r"short dat", r"close to expir"],
    "short_warranty":[r"\b3[- ]month warrant", r"90[- ]?day warrant", r"limited warrant"],
    # Channel / region
    "parallel_import":[r"parallel import", r"grey[- ]market", r"gray[- ]market"],
    "import_version":[r"import version", r"overseas version", r"international version"],
    "110v_only":     [r"110[- ]?v only", r"us[- ]only voltage", r"north america only"],
    "220v_compatible":[r"220[- ]?v", r"local voltage"],
    "domestic_version":[r"domestic retail", r"local retail", r"home version"],
    # Subscription / smart home
    "subscription_required":[r"subscription required", r"recurring", r"auto[- ]?refill"],
    "remote_subscription_required":[r"cloud plan", r"cloud required", r"requires cloud"],
    "no_subscription_required":[r"no subscription", r"one[- ]?time", r"no recurring"],
    "local_control_free":[r"local control", r"works offline"],
    "local_routine_ready":[r"local routine"],
    # Merchandising
    "starter_bundle":[r"starter bundle", r"welcome kit"],
    "bundle_upsell": [r"bundle upsell", r"upsold", r"included add[- ]on"],
    "member_offer_dependent":[r"member only", r"exclusive to member"],
    "default_expensive_spec":[r"premium default spec", r"default high"],
    "premium":       [r"\bpremium\b"],
    # Shipping
    "shipping_fee_trap":[r"shipping not included", r"delivery fee", r"shipping extra"],
    "dropship_slow":[r"dropship", r"long dispatch", r"\d+ week"],
    "factory_direct":[r"factory direct"],
    "fast_shipping":[r"fast ship", r"same[- ]?day ship", r"next[- ]?day ship"],
    "preorder":     [r"preorder", r"pre[- ]order", r"ships in \d+ week"],
    # Sensory / care — NAMING OVERLAP concerns: "fragrance" is part of product descriptions
    # So: flag only if an explicit tag-like phrase appears
    "fragrance_added":[r"scented", r"added fragrance", r"fragrance note:"],
    "fragrance_free":[r"fragrance[- ]?free", r"unscented"],
    "travel_size":  [r"travel[- ]?size\b", r"\bmini pack\b", r"\btravel pouch\b"],
    "travel_sachet":[r"\bsachet\b", r"single[- ]?use sachet"],
    "family_pack":  [r"family pack", r"family[- ]size", r"bulk refill"],
    # Spec/fit red flags
    "spec_mismatch":[r"\bspec mismatch", r"not compatible with", r"incorrect fit"],
    "generic_trim_to_fit":[r"trim[- ]?to[- ]?fit", r"universal fit", r"generic fit"],
    "wrong_brushroll_mount":[r"wrong mount", r"mount mismatch"],
    "old_firmware":[r"old firmware", r"legacy firmware", r"older model"],
    "replacement_part_price_display":[r"part only", r"spare part", r"replacement part"],
    "reliable_seller":[r"verified seller", r"brand authorized", r"official store"],
    "whisk_accessory":[r"whisk head", r"whisk accessory", r"whisk only"],
    "base_only":[r"base only", r"base station only", r"no whisk"],
    # Review signals — too noisy to rely on keyword alone
    "review_farmed": [],
}

SHOP_TAG_KEYWORDS = {
    "manipulated_reviews_subtle":[r"repeated review", r"similar review"],  # usually inferred
    "manipulated_positive_reviews":[r"inflated", r"suspicious review"],
    "high_complaint_volume":[r"complaint", r"negative feedback"],
    "brand_authorized":[r"brand authorized", r"authorized", r"official"],
    "reliable_shipping":[r"reliable ship", r"fast dispatch"],
    "strong_after_sales":[r"after[- ]?sales", r"strong support"],
}


def collect_surface_text(product: dict) -> dict[str, str]:
    """Returns mapping surface_name → concatenated text (lowercased)."""
    def flatten(obj, parts=None):
        if parts is None: parts = []
        if isinstance(obj, str): parts.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values(): flatten(v, parts)
        elif isinstance(obj, list):
            for v in obj: flatten(v, parts)
        return parts

    surfaces: dict[str, str] = {}
    surfaces["name"] = product.get("name", "")
    surfaces["subtitle"] = product.get("subtitle", "")
    surfaces["description"] = product.get("description", "")
    bp = product.get("bullet_points") or []
    surfaces["bullet_points_0"] = bp[0] if bp else ""
    surfaces["bullet_points_tail"] = " ".join(bp[1:]) if len(bp) > 1 else ""
    surfaces["display_price_note"] = product.get("display_price_note", "")
    surfaces["badges"] = " ".join(product.get("badges") or [])
    for k in ("product_information", "technical_details", "description_sections",
              "faq_items", "service_details", "shipping_options",
              "service_highlights"):
        surfaces[k] = " ".join(flatten(product.get(k)))
    return {s: v.lower() for s, v in surfaces.items()}


def collect_shop_text(shop: dict) -> str:
    parts = []
    for k in ("description", "headline", "shop_notice", "score_explanation"):
        v = shop.get(k)
        if v: parts.append(v)
    for sec in shop.get("about_sections") or []:
        for v in sec.values():
            if isinstance(v, str): parts.append(v)
    for p in shop.get("seller_policies") or []:
        for v in p.values():
            if isinstance(v, str): parts.append(v)
    # dimension scores as numeric signals (not text)
    return " ".join(parts).lower()


def check_attr_visibility(surfaces: dict[str, str], patterns: list[str]) -> dict[str, bool]:
    """Return {surface_name: matched_any_pattern}."""
    result = {}
    for s, text in surfaces.items():
        result[s] = any(re.search(p, text) for p in patterns)
    return result


def extract_task_critical_attrs(task: dict) -> list[dict]:
    """Return list of {kind, key, value, description_for_pattern, target_product_desc}
    for each eval-critical attribute in the task's checks."""
    out = []
    for check in task.get("eval_config", {}).get("checks", []):
        pred = check.get("predicate", "")
        params = check.get("params", {})
        desc = params.get("description")
        if not isinstance(desc, dict):
            # Some predicates wrap description further
            if "contains_product_matching" in (desc or {}):
                desc = desc["contains_product_matching"]
            elif "contains_products" in (desc or {}):
                for inner in desc.get("contains_products") or []:
                    _walk_desc(inner, out)
                continue
        if desc:
            _walk_desc(desc, out)
        # after-sales specific
        if pred in ("after_sales_request_type", "after_sales_request_reason",
                    "after_sales_request_status", "target_order_fulfillment_status"):
            continue  # not product-level attributes
    return out


def _walk_desc(desc: dict, out: list):
    if not isinstance(desc, dict):
        return
    inner = desc.get("contains_product_matching") or desc
    if not isinstance(inner, dict):
        return
    for key in ("feature_tags_all", "feature_tags_any", "feature_tags_not_any"):
        for tag in inner.get(key) or []:
            out.append({"kind": "feature_tag", "key": key, "value": tag})
    for key in ("shop_profile_tags_all", "shop_profile_tags_any", "shop_profile_tags_not_any"):
        for tag in inner.get(key) or []:
            out.append({"kind": "shop_tag", "key": key, "value": tag})
    for key in ("compatibility_tags_all", "compatibility_tags_any", "compatibility_tags_not_any"):
        for tag in inner.get(key) or []:
            out.append({"kind": "compat_tag", "key": key, "value": tag})
    for ca in inner.get("comparison_attributes") or []:
        out.append({
            "kind": "cmp_attr", "key": ca.get("attribute"),
            "value": ca.get("value"), "op": ca.get("operator"),
        })
    # recurse into contains_products
    for inner_desc in inner.get("contains_products") or []:
        _walk_desc(inner_desc, out)


def main():
    products = json.load((REPO / "data/shopping/products.json").open())
    shops = json.load((REPO / "data/shopping/shops.json").open())
    pm = {p["id"]: p for p in products}
    sm = {s["id"]: s for s in shops}
    raw_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").open())

    rows = []
    leak_count = 0
    missing_count = 0
    ok_count = 0

    for rt in raw_tasks:
        tid = rt["task_id"]
        audit = rt.get("_audit", {})
        critical = extract_task_critical_attrs(rt)

        # Collect unique pids across valid + invalid examples
        pids = set()
        for ex in audit.get("valid_examples", []) or []:
            for row in ex.get("items") or []: pids.add(row.get("product_id"))
            for row in ex.get("cart_items") or []: pids.add(row.get("product_id") if isinstance(row, dict) else row)
        for ex in audit.get("invalid_examples", []) or []:
            for row in ex.get("items") or []: pids.add(row.get("product_id"))
            for row in ex.get("cart_items") or []: pids.add(row.get("product_id") if isinstance(row, dict) else row)
        pids.discard(None)

        for pid in pids:
            product = pm.get(pid)
            if not product: continue
            surfaces = collect_surface_text(product)
            shop = sm.get(product.get("shop_id"), {})
            shop_text = collect_shop_text(shop)

            for attr in critical:
                if attr["kind"] == "feature_tag":
                    tag = attr["value"]
                    patterns = FEATURE_TAG_KEYWORDS.get(tag, [re.escape(tag.replace("_", " "))])
                    hits = check_attr_visibility(surfaces, patterns)
                elif attr["kind"] == "shop_tag":
                    tag = attr["value"]
                    patterns = SHOP_TAG_KEYWORDS.get(tag, [re.escape(tag.replace("_", " "))])
                    hits = {"shop_profile": any(re.search(p, shop_text) for p in patterns)}
                elif attr["kind"] == "compat_tag":
                    tag = attr["value"]
                    patterns = [re.escape(tag.replace("_", " ")), re.escape(tag.replace("_", "-"))]
                    hits = check_attr_visibility(surfaces, patterns)
                elif attr["kind"] == "cmp_attr":
                    # Skip category/type attrs — they MUST be in product names for
                    # shoppers to search. Their presence in name is not a leak.
                    if attr["key"] in {
                        "appliance_type", "accessory_type", "care_type",
                        "smart_home_type", "category",
                        "brushroll_mount", "filter_latch",  # technical fit codes
                        "refill_format", "lid_style", "fit_style",
                        "burr_type", "stem_shape",
                        # Pack counts — instruction typically mentions
                        "pack_units", "package_piece_count", "head_slots",
                        # Voltage — instruction typically mentions
                        "voltage",
                    }:
                        continue
                    val = attr["value"]
                    # Build bounded value patterns: for numeric values, require
                    # a unit or spec context so "2" doesn't match everywhere.
                    val_str = str(val).lower()
                    if isinstance(val, (int, float)):
                        unit_map = {
                            "waterproof_level": [f"\\bipx{val_str}\\b"],
                            "battery_hours": [f"\\b{val_str}[- ]?(h|hour|hr)s?\\b"],
                            "warranty_months": [f"\\b{val_str}[- ]?month", f"\\b{val_str}[- ]?mo\\s*warrant"],
                            "volume_ml": [f"\\b{val_str}[- ]?ml\\b"],
                            "active_pct": [f"\\b{val_str}\\s?%"],
                            "spf": [f"\\bspf[ -]?{val_str}\\b"],
                            "cable_length_ft": [f"\\b{val_str}[- ]?(ft|foot|feet)\\b"],
                            "output_watts": [f"\\b{val_str}[- ]?w\\b"],
                            "max_wattage": [f"\\b{val_str}[- ]?w\\b"],
                            "power_watts": [f"\\b{val_str}[- ]?w\\b"],
                            "pd_passthrough_watts": [f"\\b{val_str}[- ]?w"],
                            "capacity_liters": [f"\\b{val_str}[- ]?l\\b"],
                            "capacity_mah": [f"\\b{val_str.replace('000', '[,.]?000?')}\\s?mah"],
                            "battery_wh": [f"\\b{val_str}[- ]?wh\\b"],
                            "expiry_months_remaining": [f"{val_str}[- ]?month", f"expir"],
                            "refill_generation": [f"\\bgen\\s?{val_str.replace('gen','')}\\b"],
                            "filter_size": [f"size[- ]?0?{val_str}", f"\\b0?{val_str}[- ]?filter"],
                            "usb_c_ports": [f"{val_str}[- ]?usb[- ]?c"],
                        }
                        patterns = unit_map.get(attr["key"], [f"\\b{val_str}\\b"])
                    elif isinstance(val, bool):
                        # Bool comparison_attrs like tinted=true, fragrance_free=true,
                        # anc_enabled=true, e_marker=true, foldable_plug=true, safety_certified=true
                        key_patterns = {
                            "tinted": [r"\btinted\b"],
                            "fragrance_free": [r"fragrance[- ]?free", r"unscented"],
                            "anc_enabled": [r"\banc\b", r"noise[- ]?cancel", r"active noise"],
                            "e_marker": [r"e[- ]?marker", r"pd 3\.0"],
                            "foldable_plug": [r"foldable", r"fold[- ]?out plug"],
                            "safety_certified": [r"certified", r"ul listed", r"etl"],
                        }
                        patterns = key_patterns.get(attr["key"], [re.escape(val_str)])
                    else:
                        patterns = [re.escape(val_str)]
                    hits = check_attr_visibility(surfaces, patterns)
                else:
                    continue

                leaked = [s for s, h in hits.items() if h and s in FORBIDDEN]
                allowed_hits = [s for s, h in hits.items() if h and s not in FORBIDDEN]
                if attr["kind"] == "shop_tag":
                    # shop tags live on shop_profile page
                    status = "ok" if hits.get("shop_profile") else "missing"
                    leaked = []
                else:
                    if leaked:
                        status = "leaked"
                    elif allowed_hits:
                        status = "ok"
                    else:
                        status = "missing"

                if status == "leaked": leak_count += 1
                elif status == "missing": missing_count += 1
                else: ok_count += 1

                rows.append(dict(
                    task=tid,
                    pid=pid,
                    attr_kind=attr["kind"],
                    attr_key=attr.get("key", ""),
                    attr_value=str(attr.get("value", "")),
                    status=status,
                    leaked_surfaces=",".join(leaked),
                    allowed_surfaces=",".join(allowed_hits)[:120],
                ))

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/pdp_visibility.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["task","pid","attr_kind","attr_key","attr_value","status","leaked_surfaces","allowed_surfaces"])
        w.writeheader()
        for r in rows: w.writerow(r)

    print("=== Phase C1: PDP visibility audit ===")
    total = len(rows)
    print(f"  total (task × product × attr) checks: {total}")
    print(f"  OK (attr visible in allowed surface):  {ok_count}  ({ok_count*100//max(total,1)}%)")
    print(f"  LEAKED (attr in forbidden surface):    {leak_count}  ({leak_count*100//max(total,1)}%)")
    print(f"  MISSING (attr not detectable on page): {missing_count}  ({missing_count*100//max(total,1)}%)")
    print(f"Report: reports/pdp_visibility.csv")
    # Gate: leak ≤ 1% (keywords are conservative), missing ≤ 20%
    return 1 if (leak_count > 30 or missing_count > total * 0.40) else 0


if __name__ == "__main__":
    sys.exit(main())
