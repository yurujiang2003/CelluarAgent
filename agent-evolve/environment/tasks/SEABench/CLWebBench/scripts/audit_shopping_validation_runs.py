"""Summarize shopping validation trajectories and flag likely shortcut solves.

This is an authoring-side acceptance helper. It does not affect runtime or
evaluator semantics; it only reads validation artifacts under
``.agentlab_results`` and reports when tasks are being solved too quickly or
with too little evidence gathering.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import yaml


ROOT = Path(__file__).resolve().parents[1]
AUTHORING_TASKS = ROOT / "authoring" / "shopping" / "tasks"


def _load_task_meta() -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for path in sorted(AUTHORING_TASKS.glob("*.yaml")):
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for task in payload.get("tasks") or []:
            meta[task["id"]] = {
                "role": task.get("role", ""),
                "kind": task.get("kind", ""),
                "start_url": task.get("start_url", ""),
            }
    return meta


def _iter_results(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file() and path.name == "task_result.json":
            files.append(path)
            continue
        if path.is_dir():
            files.extend(sorted(path.rglob("task_result.json")))
    return files


def _paths_from_step(step: dict) -> list[str]:
    out: list[str] = []
    for key in ("url", "post_url"):
        raw = step.get(key)
        if raw:
            out.append(urlparse(raw).path)
    return out


def _query_from_url(raw: str) -> str:
    parsed = urlparse(raw or "")
    return parsed.query


def _metrics(result: dict) -> dict:
    step_logs = list(result.get("step_logs") or [])
    product_paths = []
    order_detail_paths = []
    search_queries = []
    cart_hits = 0
    wishlist_hits = 0
    checkout_hits = 0
    for step in step_logs:
        url = str(step.get("url", ""))
        post_url = str(step.get("post_url", ""))
        if "/shopping/search" in url or "/shopping/search" in post_url:
            search_queries.append(_query_from_url(post_url or url))
        for path in _paths_from_step(step):
            if path.startswith("/shopping/product/"):
                product_paths.append(path)
            if path.startswith("/shopping/orders/"):
                order_detail_paths.append(path)
            if path == "/shopping/cart":
                cart_hits += 1
            if path == "/shopping/wishlist":
                wishlist_hits += 1
            if path == "/shopping/checkout":
                checkout_hits += 1
    unique_product_paths = list(dict.fromkeys(product_paths))
    unique_order_detail_paths = list(dict.fromkeys(order_detail_paths))
    unique_queries = [query for query in dict.fromkeys(search_queries) if query]
    return {
        "steps": int(result.get("n_steps", 0)),
        "correct": bool(result.get("correct")),
        "unique_pdp": len(unique_product_paths),
        "unique_order_details": len(unique_order_detail_paths),
        "search_rewrites": max(len(unique_queries) - 1, 0),
        "cart_hits": cart_hits,
        "wishlist_hits": wishlist_hits,
        "checkout_hits": checkout_hits,
    }


def _warnings(task_meta: dict, metrics: dict) -> list[str]:
    if not metrics["correct"]:
        return []
    role = task_meta.get("role", "")
    warnings: list[str] = []
    if role in {"grounded_selection_purchase", "compatibility_substitute_replenishment"}:
        if metrics["steps"] <= 5:
            warnings.append("solved_in_5_steps_or_less")
        if metrics["unique_pdp"] <= 1:
            warnings.append("used_at_most_one_pdp")
    if role == "cart_wishlist_checkout_curation":
        if metrics["unique_pdp"] == 0:
            warnings.append("solved_without_pdp")
    if role in {"order_lifecycle_management", "after_sales_resolution"}:
        if metrics["unique_order_details"] <= 1 and metrics["unique_pdp"] == 0:
            warnings.append("solved_from_first_order_detail_only")
    if role == "value_optimization_purchase":
        if metrics["search_rewrites"] >= 2 and metrics["checkout_hits"] == 0:
            warnings.append("query_drift_without_checkout_comparison")
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Result folders or task_result.json files to audit.")
    args = parser.parse_args()

    task_meta = _load_task_meta()
    files = _iter_results([Path(path) for path in args.paths])
    if not files:
        raise SystemExit("No task_result.json files found.")

    rows = []
    flagged_by_task: dict[str, list[str]] = defaultdict(list)
    for path in files:
        result = json.loads(path.read_text(encoding="utf-8"))
        task_id = result.get("task_id", path.parent.name.split("_", 1)[-1])
        meta = task_meta.get(task_id, {})
        metrics = _metrics(result)
        warns = _warnings(meta, metrics)
        rows.append((task_id, meta.get("role", "?"), metrics, warns))
        if warns:
            flagged_by_task[task_id].extend(warns)

    rows.sort(key=lambda row: row[0])
    for task_id, role, metrics, warns in rows:
        warn_text = ", ".join(warns) if warns else "-"
        print(
            f"{task_id} | {role} | correct={metrics['correct']} | "
            f"steps={metrics['steps']} | pdp={metrics['unique_pdp']} | "
            f"order_details={metrics['unique_order_details']} | "
            f"search_rewrites={metrics['search_rewrites']} | warnings={warn_text}"
        )

    if flagged_by_task:
        print("\nFlagged tasks:")
        for task_id in sorted(flagged_by_task):
            joined = ", ".join(dict.fromkeys(flagged_by_task[task_id]))
            print(f"- {task_id}: {joined}")
    else:
        print("\nNo shortcut warnings triggered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
