#!/usr/bin/env python3
"""Phase D: compute search ranking percentile for each task's valid product(s).

For every task whose start_url is of form /shopping/search?q=..., we verify
the valid example's correct product ranks in the last 40% (percentile ∈
[0.60, 0.95]) of the returned list. For wave5 tasks that currently use
/shopping/ (no search), we try a list of candidate queries and find the first
one that places the valid product in the target band.

Uses the in-process `_sort_search_results` from cwb.server.shopping.routes
(no HTTP; no Flask needed).

Outputs:
  reports/search_rank.csv — per-task rank/percentile report
  patches/search_start_urls.yaml — suggested start_url + rank_band
                                    updates for wave5 (manually apply)
"""
from __future__ import annotations

import csv
import json
import sys
import yaml
from pathlib import Path
from urllib.parse import urlparse, parse_qs

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Import the real ranking function
from cwb.server.shopping.routes import _sort_search_results, _search_relevance_score


# Candidate queries to try per category / keyword. Conservative — must
# return enough matching products that valid can fall into last 40%.
CANDIDATE_QUERIES_BY_TASK = {
    "shop_iccl1_078": ["outdoor speaker", "speaker", "bluetooth speaker"],
    "shop_iccl1_079": ["styling wand", "hair wand", "hair"],
    "shop_iccl1_080": ["headset", "headphones", "earbuds"],
    "shop_iccl1_081": ["sunscreen", "tinted", "skincare"],
    "shop_iccl1_082": [],  # basket from /shopping/ — keep
    "shop_iccl1_083": [],  # basket from /shopping/
    "shop_iccl1_084": [],  # deals basket
    "shop_iccl1_085": [],  # deals basket
    "shop_iccl1_086": [],  # deals basket
    "shop_iccl1_087": [],  # basket
    "shop_iccl1_088": [],  # basket
    "shop_iccl1_089": ["milk frother", "frother", "whisk"],
    "shop_iccl1_090": ["cloud plug", "cloudhub plug", "smart plug", "plug"],
    "shop_iccl1_091": ["floss", "floss refill"],
    "shop_iccl1_092": ["vitamin c", "serum", "skincare"],
    # T093-T097 are cart/wishlist — no search start_url
    "shop_iccl1_098": [],  # orders-based (cancel preorder)
    "shop_iccl1_099": [],  # orders-based
    "shop_iccl1_100": [],  # orders-based
    "shop_iccl1_101": ["brushroll", "vacuum brushroll", "cleanpath"],
    # T102-T107 are after_sales — no search start_url
}


def load_world():
    products = json.load((REPO / "data/shopping/products.json").open())
    return products


def compute_rank(products: list[dict], query: str, target_pids: set[int]) -> tuple[int, int, float]:
    """Return (rank, total, percentile) for the first target pid found.
    percentile = rank / total, so 1.0 = last position."""
    candidates = [p for p in products if _search_relevance_score(p, query.lower()) > 0]
    ranked = _sort_search_results(candidates, query.lower(), None)
    for i, p in enumerate(ranked, start=1):
        if p["id"] in target_pids:
            return i, len(ranked), i / len(ranked)
    return -1, len(ranked), -1.0


def _valid_pids(task: dict) -> set[int]:
    pids = set()
    for ex in task.get("_audit", {}).get("valid_examples", []) or []:
        for row in ex.get("items") or []:
            pids.add(row.get("product_id"))
    pids.discard(None)
    return pids


def main():
    products = load_world()
    tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").open())

    rows = []
    existing_fail = 0
    wave5_fixable = 0
    wave5_unfixable = 0

    patches: dict[str, dict] = {}

    for t in tasks:
        tid = t["task_id"]
        start_url = t.get("start_url", "")
        parsed = urlparse(start_url)
        is_search = parsed.path == "/shopping/search"
        pids = _valid_pids(t)
        if not pids:
            continue

        if is_search:
            q = (parse_qs(parsed.query).get("q") or [""])[0].replace("+", " ").strip()
            if not q:
                continue
            rank, total, pct = compute_rank(products, q, pids)
            in_band = 0.50 <= pct <= 1.0 if pct > 0 else False
            rows.append(dict(
                task=tid, current_start_url=start_url,
                chosen_query=q, rank=rank, total=total,
                percentile=f"{pct:.3f}" if pct > 0 else "N/A",
                in_band=in_band, category="existing_search",
                suggested_query="",
            ))
            if not in_band:
                existing_fail += 1
            continue

        # Non-search start_url: try candidates (wave5 tasks only)
        candidates = CANDIDATE_QUERIES_BY_TASK.get(tid, [])
        if not candidates:
            rows.append(dict(
                task=tid, current_start_url=start_url,
                chosen_query="", rank=-1, total=0,
                percentile="N/A", in_band="N/A",
                category="no_search_needed",
                suggested_query="",
            ))
            continue

        # Try candidates in order, pick first that places valid in band
        best = None
        for q in candidates:
            rank, total, pct = compute_rank(products, q, pids)
            if rank < 0:
                continue
            in_band = 0.50 <= pct <= 1.0
            if in_band:
                best = (q, rank, total, pct)
                break
            # keep best (closest to band) as fallback
            if best is None or abs(pct - 0.80) < abs(best[3] - 0.80):
                best = (q, rank, total, pct)

        if best is None:
            rows.append(dict(
                task=tid, current_start_url=start_url,
                chosen_query="", rank=-1, total=0,
                percentile="N/A", in_band=False,
                category="wave5_unfixable", suggested_query="",
            ))
            wave5_unfixable += 1
            continue

        q, rank, total, pct = best
        in_band = 0.50 <= pct <= 1.0
        rows.append(dict(
            task=tid, current_start_url=start_url,
            chosen_query=q, rank=rank, total=total,
            percentile=f"{pct:.3f}",
            in_band=in_band,
            category="wave5_fixable" if in_band else "wave5_outband",
            suggested_query=q,
        ))
        if in_band:
            patches[tid] = {
                "start_url": f"/shopping/search?q={q.replace(' ', '+')}",
                "rank_band": [0.55, 1.0],
            }
            wave5_fixable += 1
        else:
            wave5_unfixable += 1

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/search_rank.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                          ["task","current_start_url","chosen_query","rank","total","percentile","in_band","category","suggested_query"])
        w.writeheader()
        for r in rows: w.writerow(r)

    (REPO / "patches").mkdir(exist_ok=True)
    with (REPO / "patches/search_start_urls.yaml").open("w") as f:
        yaml.safe_dump(patches, f, sort_keys=True)

    print("=== Phase D: search ranking audit ===")
    print(f"  tasks examined:                {len(rows)}")
    print(f"  existing search tasks out-of-band: {existing_fail}")
    print(f"  wave5 fixable (patch ready):   {wave5_fixable}")
    print(f"  wave5 unfixable/out-of-band:   {wave5_unfixable}")
    print(f"Report:  reports/search_rank.csv")
    print(f"Patches: patches/search_start_urls.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
