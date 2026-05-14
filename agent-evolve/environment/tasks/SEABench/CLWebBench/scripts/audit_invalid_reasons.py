#!/usr/bin/env python3
"""Stage B2: for every invalid_example that carries ``expected_reason_contains``,
verify the evaluator's ``details`` actually contains that substring.

Re-uses the audit pipeline in audit_examples_pass.py: we run the same harness
but collect a separate report for reason-mismatch cases.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Reuse the harness helpers from the other audit script
from audit_examples_pass import (  # noqa: E402
    fresh_state,
    load_world,
    mutate_state,
)
from cwb.evaluation.shopping import evaluate_shopping  # noqa: E402
from cwb.tasks.registry import TaskRegistry  # noqa: E402


def run():
    products, product_map, shops, shop_map, coupons, coupon_map = load_world()
    raw_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").open())
    reg = TaskRegistry()

    rows = []
    total_with_hint = 0
    mismatches = 0
    missing_hint = 0
    for rt in raw_tasks:
        tid = rt["task_id"]
        audit = rt.get("_audit", {})
        task_cfg = reg.get(tid)
        setup = rt.get("setup_config") or {}
        invalid_examples = audit.get("invalid_examples") or []
        for i, ex in enumerate(invalid_examples):
            hint = ex.get("expected_reason_contains")
            if not hint:
                missing_hint += 1
                continue
            total_with_hint += 1
            try:
                state = fresh_state(setup, product_map, shop_map, coupon_map)
                mutate_state(
                    rt, state, ex, products, shops, coupons,
                    product_map, shop_map, coupon_map,
                )
                server_state = state.to_dict()
                res = evaluate_shopping(task_cfg, server_state, reward_mode="fractional")
                ok = hint in (res.details or "")
            except Exception as exc:
                rows.append(dict(
                    task=tid, idx=i, name=ex.get("name", ""),
                    hint=hint, actual_details="EXCEPTION: " + str(exc)[:120],
                    match=False,
                ))
                mismatches += 1
                continue
            rows.append(dict(
                task=tid, idx=i, name=ex.get("name", ""),
                hint=hint, actual_details=(res.details or "")[:200],
                match=ok,
            ))
            if not ok:
                mismatches += 1

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/invalid_reason_mismatch.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "idx", "name", "hint", "actual_details", "match"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== Stage B2: expected_reason_contains audit ===")
    print(f"  invalid_examples with hint:    {total_with_hint}")
    print(f"  invalid_examples w/o hint:     {missing_hint}")
    print(f"  mismatches:                    {mismatches}")
    if total_with_hint:
        print(f"  mismatch rate:                 {mismatches/total_with_hint*100:.1f}%")
    print(f"Report: reports/invalid_reason_mismatch.csv")
    return total_with_hint, mismatches


if __name__ == "__main__":
    total, miss = run()
    # pass gate: mismatch rate <= 20% if any hints present
    if total and (miss / total) > 0.20:
        sys.exit(1)
