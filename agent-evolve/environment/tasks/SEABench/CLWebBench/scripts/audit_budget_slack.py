#!/usr/bin/env python3
"""Stage E lite: budget slack audit.

For every authored task that declares ``budget``, compute the slack between
the budget and the cheapest valid_example final price. Flag too_tight
(< 5%), too_loose (> 50%), and infeasible (slack < 0).

Outputs reports/budget_slack.csv. Does not modify any source.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cwb.evaluation.shopping_density import _candidate_server_state, _load_catalog  # noqa: E402
from cwb.server.shopping.state import build_state_item  # noqa: E402


def _budgets_from_authoring() -> dict[str, float]:
    """Map task_id → budget by reading authoring/."""
    budgets: dict[str, float] = {}
    for path in sorted((REPO / "authoring/shopping/tasks").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for t in data.get("tasks") or []:
            if t.get("budget") is not None:
                budgets[t["id"]] = float(t["budget"])
    return budgets


def _compute_min_valid_price(task: dict, products_by_id: dict, shops_by_id: dict, coupons: list) -> float | None:
    """Compute the cheapest pricing of the valid_example item set, using the
    runtime-compiled valid_examples (which carry resolved product_ids)."""
    valid_examples = task.get("_audit", {}).get("valid_examples") or []
    if not valid_examples:
        return None
    best: float | None = None
    for ex in valid_examples:
        items = ex.get("items") or []
        state_items = []
        ok = True
        for item in items:
            if not isinstance(item, dict):
                ok = False
                break
            pid = item.get("product_id")
            product = products_by_id.get(pid)
            if not product:
                ok = False
                break
            shop = shops_by_id.get(product.get("shop_id"))
            if not shop:
                ok = False
                break
            spec_label = item.get("spec_label")
            if not spec_label:
                spec_label = (product.get("specs") or [{}])[0].get("label")
            built = build_state_item(product, shop_name=shop.get("name", ""), spec_label=spec_label)
            built["quantity"] = item.get("quantity", 1)
            state_items.append(built)
        if not ok or not state_items:
            continue
        state = _candidate_server_state(state_items, shops=shops_by_id, coupons=coupons)
        price = float(state["last_order"]["final_price"])
        if best is None or price < best:
            best = price
    return best


def main():
    products_runtime = json.loads((REPO / "data/shopping/products.json").read_text())
    products_by_id = {p["id"]: p for p in products_runtime}
    shops_runtime = json.loads((REPO / "data/shopping/shops.json").read_text())
    shops_by_id = {s["id"]: s for s in shops_runtime}
    coupons = json.loads((REPO / "data/shopping/coupons.json").read_text())
    runtime_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").read_text(encoding="utf-8")) or []
    runtime_by_id = {t["task_id"]: t for t in runtime_tasks}
    budgets = _budgets_from_authoring()

    rows = []
    for tid, budget in sorted(budgets.items()):
        task = runtime_by_id.get(tid)
        if task is None:
            rows.append(dict(task=tid, budget=f"{budget:.2f}", valid_price="N/A", slack="N/A", verdict="TASK_NOT_COMPILED"))
            continue
        try:
            min_price = _compute_min_valid_price(task, products_by_id, shops_by_id, coupons)
        except Exception as exc:
            rows.append(dict(task=tid, budget=f"{budget:.2f}", valid_price="ERR", slack="N/A", verdict=f"PRICING_ERR:{exc}"))
            continue
        if min_price is None:
            rows.append(dict(task=tid, budget=f"{budget:.2f}", valid_price="N/A", slack="N/A", verdict="VALID_UNRESOLVED"))
            continue
        slack = (budget - min_price) / budget if budget else 0.0
        if min_price > budget:
            verdict = "INFEASIBLE"
        elif slack < 0.05:
            verdict = "TOO_TIGHT"
        elif slack > 0.50:
            verdict = "TOO_LOOSE"
        else:
            verdict = "OK"
        rows.append(dict(task=tid, budget=f"{budget:.2f}", valid_price=f"{min_price:.2f}",
                         slack=f"{slack*100:.1f}%", verdict=verdict))

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/budget_slack.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "budget", "valid_price", "slack", "verdict"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("=== Stage E1: budget slack audit ===")
    print(f"  tasks with budget:  {len(rows)}")
    for verdict, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {verdict:20} {n}")
    print(f"Report: reports/budget_slack.csv")


if __name__ == "__main__":
    sys.exit(main() or 0)
