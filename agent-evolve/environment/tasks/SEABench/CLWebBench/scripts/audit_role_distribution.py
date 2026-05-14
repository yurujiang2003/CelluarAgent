#!/usr/bin/env python3
"""Stage E lite: role distribution + per-role agent performance audit.

Cross-references:
- 107 tasks × `_audit.task_role` distribution
- The latest agent run results
  (.agentlab_results/2026-04-25_00-51-20_shop-iso-validate-1-107)

Outputs:
- reports/role_distribution.csv (per-role: count, avg_reward, n_correct, n_zero)
- console summary
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
RUN_DIR = REPO.parent / ".agentlab_results" / "2026-04-25_00-51-20_shop-iso-validate-1-107"


def main():
    runtime_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").read_text(encoding="utf-8")) or []
    role_by_id = {t["task_id"]: t.get("_audit", {}).get("task_role") or "<no_role>" for t in runtime_tasks}

    rewards: dict[str, float] = {}
    correct: dict[str, bool] = {}
    if RUN_DIR.exists():
        for path in sorted(RUN_DIR.glob("*/[0-9]*/task_result.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            tid = data.get("task_id")
            if tid:
                rewards[tid] = data.get("reward", 0.0)
                correct[tid] = bool(data.get("correct"))

    per_role: dict[str, list[float]] = defaultdict(list)
    per_role_zero: dict[str, int] = defaultdict(int)
    per_role_correct: dict[str, int] = defaultdict(int)
    role_count: dict[str, int] = defaultdict(int)

    for tid, role in role_by_id.items():
        role_count[role] += 1
        if tid in rewards:
            per_role[role].append(rewards[tid])
            if rewards[tid] == 0.0:
                per_role_zero[role] += 1
            if correct.get(tid):
                per_role_correct[role] += 1

    rows = []
    for role in sorted(role_count):
        n = role_count[role]
        rs = per_role.get(role, [])
        avg = sum(rs) / len(rs) if rs else 0.0
        rows.append(dict(
            role=role, n_tasks=n,
            n_with_run=len(rs),
            avg_reward=f"{avg:.3f}",
            n_correct=per_role_correct.get(role, 0),
            n_zero=per_role_zero.get(role, 0),
        ))

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/role_distribution.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["role", "n_tasks", "n_with_run", "avg_reward", "n_correct", "n_zero"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== Stage E3: role distribution + per-role performance ===")
    print(f"  total tasks: {sum(role_count.values())}")
    print(f"  distinct roles: {len(role_count)}")
    print(f"  run results matched: {len(rewards)}")
    print()
    print(f"  {'role':40} {'n':>4} {'avg_reward':>10} {'correct':>8} {'zero':>6}")
    for r in rows:
        print(f"  {r['role'][:40]:40} {r['n_tasks']:>4} {r['avg_reward']:>10} {r['n_correct']:>8} {r['n_zero']:>6}")
    print(f"\nReport: reports/role_distribution.csv")


if __name__ == "__main__":
    sys.exit(main() or 0)
