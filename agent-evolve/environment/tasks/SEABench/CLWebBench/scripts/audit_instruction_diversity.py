#!/usr/bin/env python3
"""Stage F lite: instruction diversity audit.

Detects clusters of instructions that begin similarly (first 3 words / first
5 words). High repetition makes the bench feel monotonous and lets a model
pattern-match openings rather than read the actual ask.

Outputs reports/instruction_diversity.csv (per-task) +
reports/instruction_diversity_clusters.csv (group view).
"""
from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _norm(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z']+", text or "")]


def main():
    runtime_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").read_text(encoding="utf-8")) or []
    rows = []
    by_3gram: dict[str, list[str]] = defaultdict(list)
    by_5gram: dict[str, list[str]] = defaultdict(list)

    for t in runtime_tasks:
        instr = (t.get("instruction") or "").strip()
        words = _norm(instr)
        prefix3 = " ".join(words[:3])
        prefix5 = " ".join(words[:5])
        rows.append(dict(task=t["task_id"], prefix3=prefix3, prefix5=prefix5,
                         instruction=instr[:140]))
        by_3gram[prefix3].append(t["task_id"])
        by_5gram[prefix5].append(t["task_id"])

    # Cluster summary: only report 3-gram clusters with ≥3 tasks
    clusters = []
    for prefix, tids in sorted(by_3gram.items(), key=lambda kv: -len(kv[1])):
        if len(tids) >= 3:
            clusters.append(dict(prefix3=prefix, n_tasks=len(tids), tasks=",".join(tids)))

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/instruction_diversity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "prefix3", "prefix5", "instruction"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with (REPO / "reports/instruction_diversity_clusters.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prefix3", "n_tasks", "tasks"])
        w.writeheader()
        for c in clusters:
            w.writerow(c)

    total_unique = len(by_3gram)
    print("=== Stage F2: instruction diversity ===")
    print(f"  total tasks:                   {len(rows)}")
    print(f"  distinct 3-word prefixes:      {total_unique}")
    print(f"  distinct 5-word prefixes:      {len(by_5gram)}")
    print(f"  clusters (3-gram, ≥3 tasks):   {len(clusters)}")
    if clusters:
        for c in clusters[:10]:
            print(f"    {c['n_tasks']}× {c['prefix3']!r}")
    print(f"\nReports:")
    print(f"  reports/instruction_diversity.csv")
    print(f"  reports/instruction_diversity_clusters.csv")


if __name__ == "__main__":
    sys.exit(main() or 0)
