#!/usr/bin/env python3
"""Stage E lite: invalid_examples failure-mode diversity audit.

Each purchase / compatibility task should test a variety of failure modes
through its invalid_examples. We map each invalid_example's expected
failure into a coarse mode (feature_tag / shop_profile / cmp_attr / price /
compat / condition / coupon / other) by looking at the example's
``expected_reason_contains`` field plus the underlying eval output. Tasks
with < 2 distinct modes covered are flagged.

Outputs reports/failure_mode_diversity.csv. Does not modify any source.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cwb.evaluation.shopping import evaluate_shopping  # noqa: E402
from cwb.tasks.schema import TaskConfig  # noqa: E402
from tests.task_audit import build_server_state  # noqa: E402


PURCHASE_ROLES = {
    "constraint_grounded_purchase",
    "basket_and_voucher_optimization",
    "compatibility_and_substitute_purchase",
    "grounded_selection_purchase",
    "value_optimization_purchase",
    "compatibility_substitute_replenishment",
    "cart_wishlist_checkout_curation",
}

KEYWORD_TO_MODE: list[tuple[str, str]] = [
    ("feature_tags_not_any", "feature_tag"),
    ("feature_tags_all", "feature_tag"),
    ("feature_tags_any", "feature_tag"),
    ("shop_profile_tags_not_any", "shop_profile"),
    ("shop_profile_tags_all", "shop_profile"),
    ("shop_verified", "shop_profile"),
    ("compatibility_tags_all", "compat"),
    ("comparison_attributes", "cmp_attr"),
    ("voltage", "cmp_attr"),
    ("Final price", "price"),
    ("price exceeds", "price"),
    ("not cheapest", "price"),
    ("budget", "price"),
    ("condition", "condition"),
    ("coupon", "coupon"),
    ("Must-pass", "must_pass"),
    ("ambiguous", "ambiguous"),
    ("after_sales", "after_sales"),
    ("after-sales", "after_sales"),
]


def _classify(details: str) -> set[str]:
    found: set[str] = set()
    for kw, mode in KEYWORD_TO_MODE:
        if kw.lower() in (details or "").lower():
            found.add(mode)
    if not found:
        found.add("other")
    return found


def main():
    runtime_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").read_text(encoding="utf-8")) or []
    rows = []
    flagged = 0
    too_few = 0

    for raw in runtime_tasks:
        role = raw.get("_audit", {}).get("task_role")
        if role not in PURCHASE_ROLES:
            continue
        tid = raw["task_id"]
        clean = {k: v for k, v in raw.items() if k != "_audit"}
        task = TaskConfig(**clean)
        invalids = raw.get("_audit", {}).get("invalid_examples") or []
        modes_seen: set[str] = set()
        per_invalid: list[dict] = []
        for ex in invalids:
            try:
                state = build_server_state(ex)
                result = evaluate_shopping(task, state, reward_mode="binary")
            except Exception as exc:
                per_invalid.append(dict(name=ex.get("name"), modes="ERR", details=str(exc)[:80]))
                continue
            modes = _classify(result.details)
            modes_seen.update(modes)
            per_invalid.append(dict(name=ex.get("name"), modes="|".join(sorted(modes)),
                                    details=(result.details or "")[:120]))
        verdict = "OK" if len(modes_seen) >= 2 else ("LOW_DIVERSITY" if len(invalids) >= 2 else "TOO_FEW")
        if verdict != "OK":
            flagged += 1
            if verdict == "TOO_FEW":
                too_few += 1
        rows.append(dict(
            task=tid, role=role,
            n_invalid=len(invalids),
            distinct_modes=len(modes_seen),
            modes="|".join(sorted(modes_seen)) if modes_seen else "",
            verdict=verdict,
        ))

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/failure_mode_diversity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "role", "n_invalid", "distinct_modes", "modes", "verdict"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== Stage E2: failure-mode diversity audit ===")
    print(f"  purchase tasks audited: {len(rows)}")
    print(f"  flagged total:          {flagged}")
    print(f"    of which TOO_FEW (<2 invalid_examples): {too_few}")
    print(f"    of which LOW_DIVERSITY (≥2 invalid but only 1 mode):  {flagged - too_few}")
    print(f"Report: reports/failure_mode_diversity.csv")


if __name__ == "__main__":
    sys.exit(main() or 0)
