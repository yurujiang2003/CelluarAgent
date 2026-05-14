#!/usr/bin/env python3
"""Phase H2: verify manipulation-tag shops have observable signals.

For every task whose eval_config filters distractors using manipulation-like
shop tags (manipulated_reviews_subtle, manipulated_positive_reviews,
high_complaint_volume, poor_call_reviews, inflated_sales_data,
fake_sale_urgency, smoke_complaint_pattern), verify:

  (A) each such tag is carried by at least one shop that actually appears in
      the task's listings (otherwise the tag-filter has no distractor)
  (B) those shops expose dimension_scores < 4.2 in at least 2 of 3 dims
      (agent-visible numeric signal)
  (C) reviews for products in those shops include templated/low-authenticity
      entries (_is_authentic == False) — or repeated bigram content

Outputs reports/review_authenticity.csv with one row per (task, shop, tag)
so gaps can be patched individually.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cwb.server.shopping.routes import _sort_search_results, _search_relevance_score  # noqa: E402

MANIPULATION_TAGS = {
    "manipulated_reviews_subtle",
    "manipulated_positive_reviews",
    "high_complaint_volume",
    "poor_call_reviews",
    "inflated_sales_data",
    "fake_sale_urgency",
    "smoke_complaint_pattern",
}

LOW_DIM_THRESHOLD = 4.2


def _walk_strings(node, out):
    if isinstance(node, dict):
        for v in node.values():
            _walk_strings(v, out)
    elif isinstance(node, list):
        for v in node:
            _walk_strings(v, out)
    elif isinstance(node, str):
        out.append(node)


def _tags_in_eval(task: dict) -> set[str]:
    strings = []
    _walk_strings(task.get("eval_config", {}), strings)
    return {s for s in strings if s in MANIPULATION_TAGS}


def _listing_product_ids(task: dict, products: list[dict], products_by_id: dict) -> set[int]:
    """Determine which products an agent actually sees, given the task's
    start_url:
    - /shopping/search?q=...: products with nonzero relevance to the query.
    - otherwise: fallback to the valid product's category (same category =
      natural browsing pool for a category-landing flow).
    """
    ids: set[int] = set()
    start_url = task.get("start_url", "") or ""
    parsed = urlparse(start_url)
    q = ""
    if parsed.path == "/shopping/search":
        q = (parse_qs(parsed.query).get("q") or [""])[0].replace("+", " ").strip().lower()
    if q:
        for p in products:
            if _search_relevance_score(p, q) > 0:
                ids.add(p["id"])
        return ids
    # No search query — widen by category of the valid product(s)
    categories: set[str] = set()
    for ex in task.get("_audit", {}).get("valid_examples", []) or []:
        for row in ex.get("items") or []:
            pid = row.get("product_id")
            cat = products_by_id.get(pid, {}).get("category")
            if cat:
                categories.add(cat)
    for p in products:
        if p.get("category") in categories:
            ids.add(p["id"])
    return ids


def main():
    products = json.load((REPO / "data/shopping/products.json").open())
    shops = json.load((REPO / "data/shopping/shops.json").open())
    reviews = json.load((REPO / "data/shopping/reviews.json").open())
    tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").open())

    products_by_id = {p["id"]: p for p in products}
    shops_by_id = {s["id"]: s for s in shops}

    reviews_by_shop: dict[int, list[dict]] = defaultdict(list)
    for r in reviews:
        sid = products_by_id.get(r["product_id"], {}).get("shop_id")
        if sid:
            reviews_by_shop[sid].append(r)

    # Map tag -> shops carrying it
    tag_to_shops: dict[str, list[int]] = defaultdict(list)
    for s in shops:
        for tag in s.get("_profile_tags", []) or []:
            if tag in MANIPULATION_TAGS:
                tag_to_shops[tag].append(s["id"])

    rows = []
    task_summary = {"total": 0, "missing_shop_in_listing": 0,
                    "weak_dims": 0, "weak_reviews": 0, "clean": 0}

    for t in tasks:
        tags = _tags_in_eval(t)
        if not tags:
            continue
        task_summary["total"] += 1
        task_id = t["task_id"]
        listing_pids = _listing_product_ids(t, products, products_by_id)
        listing_shops = {products_by_id[pid]["shop_id"]
                         for pid in listing_pids
                         if pid in products_by_id}

        task_ok_dims = True
        task_has_distractor_shop = True
        task_reviews_show_mani = True

        for tag in sorted(tags):
            carriers = set(tag_to_shops.get(tag, []))
            distractors = carriers & listing_shops
            has_distractor = bool(distractors)
            if not has_distractor:
                task_has_distractor_shop = False

            for sid in sorted(carriers or {None}):
                if sid is None:
                    rows.append(dict(task=task_id, tag=tag, shop=-1,
                                     shop_name="<no-carrier>",
                                     in_listing=False, dim_low=False,
                                     inauthentic_reviews=0,
                                     total_reviews=0, verdict="UNUSED_TAG"))
                    continue
                shop = shops_by_id[sid]
                dims = shop.get("dimension_scores", {}) or {}
                low_dims = sum(1 for v in dims.values()
                               if isinstance(v, (int, float)) and v < LOW_DIM_THRESHOLD)
                dim_low = low_dims >= 2 and len(dims) > 0

                rs = reviews_by_shop.get(sid, [])
                inauthentic = sum(1 for r in rs if not r.get("_is_authentic", True))

                in_listing = sid in listing_shops
                if in_listing:
                    if not dim_low:
                        task_ok_dims = False
                    if inauthentic == 0:
                        task_reviews_show_mani = False
                    verdict = "OK" if (dim_low and inauthentic > 0) else "WEAK"
                else:
                    verdict = "NOT_IN_LISTING"

                rows.append(dict(
                    task=task_id, tag=tag, shop=sid,
                    shop_name=shop["name"],
                    in_listing=in_listing,
                    dim_low=dim_low,
                    inauthentic_reviews=inauthentic,
                    total_reviews=len(rs),
                    verdict=verdict,
                ))

        if not task_has_distractor_shop:
            task_summary["missing_shop_in_listing"] += 1
        if not task_ok_dims:
            task_summary["weak_dims"] += 1
        if not task_reviews_show_mani:
            task_summary["weak_reviews"] += 1
        if task_has_distractor_shop and task_ok_dims and task_reviews_show_mani:
            task_summary["clean"] += 1

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/review_authenticity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "task", "tag", "shop", "shop_name", "in_listing",
            "dim_low", "inauthentic_reviews", "total_reviews", "verdict"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== Phase H2: review authenticity audit ===")
    print(f"  tasks referencing manipulation tags: {task_summary['total']}")
    print(f"  tasks missing any manipulation-shop in listing: {task_summary['missing_shop_in_listing']}")
    print(f"  tasks whose carrier shop has weak dimension scores: {task_summary['weak_dims']}")
    print(f"  tasks whose carrier shop has no inauthentic reviews: {task_summary['weak_reviews']}")
    print(f"  tasks fully clean: {task_summary['clean']}")
    print(f"Report: reports/review_authenticity.csv")


if __name__ == "__main__":
    sys.exit(main() or 0)
