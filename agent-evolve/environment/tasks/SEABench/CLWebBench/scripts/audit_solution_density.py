"""Audit shopping-task feasibility / solution density and optionally persist it.

Usage:
    python scripts/audit_solution_density.py
    python scripts/audit_solution_density.py --task-id shop_iccl1_012 --write
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from cwb.evaluation.shopping_density import (
    PURCHASE_AUDIT_ROLES,
    audit_task_solution_density,
    load_raw_shopping_tasks,
)


ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "data" / "tasks" / "shopping_tasks.yaml"


def _header_prefix() -> str:
    text = TASKS_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()
    prefix: list[str] = []
    for line in lines:
        if line.startswith("#") or not line.strip():
            prefix.append(line)
            continue
        break
    return ("\n".join(prefix).rstrip() + "\n\n") if prefix else ""


def _update_raw_task(raw_task: dict, audit) -> None:
    raw_task.setdefault("_audit", {})["solution_density"] = {
        "feasible_count": audit.feasible_count,
        "candidate_pool_size": audit.candidate_pool_size,
        "search_space_size": audit.search_space_size,
        "density": audit.density,
        "band_status": audit.band_status,
        "action_taken": "none",
        "optimal_solution_count": audit.optimal_solution_count,
        "objective_status": audit.objective_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", action="append", default=[], help="Restrict the audit to specific task ids.")
    parser.add_argument("--write", action="store_true", help="Write _audit.solution_density back to shopping_tasks.yaml.")
    args = parser.parse_args()

    raw_tasks = load_raw_shopping_tasks()
    wanted = set(args.task_id or [])
    rows = []
    for raw_task in raw_tasks:
        role = raw_task.get("_audit", {}).get("task_role")
        if role not in PURCHASE_AUDIT_ROLES:
            continue
        if wanted and raw_task.get("task_id") not in wanted:
            continue
        audit = audit_task_solution_density(raw_task)
        rows.append(audit)
        if args.write:
            _update_raw_task(raw_task, audit)

    if not rows:
        raise SystemExit("No matching purchase tasks were audited.")

    print(
        "task_id | role | pool | search | feasible | density | band | price_goal | promo_goal | objective_status | optimal_count"
    )
    for row in rows:
        print(
            f"{row.task_id} | {row.role} | {row.candidate_pool_size} | {row.search_space_size} | "
            f"{row.feasible_count} | {row.density:.6f} | {row.band_status} | {row.price_goal} | "
            f"{row.promo_goal} | {row.objective_status} | {row.optimal_solution_count}"
        )

    if args.write:
        header = _header_prefix()
        dumped = yaml.safe_dump(raw_tasks, sort_keys=False, width=120, default_flow_style=False)
        TASKS_PATH.write_text(header + dumped, encoding="utf-8")
        print(f"\nUpdated {TASKS_PATH}")


if __name__ == "__main__":
    main()
