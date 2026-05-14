#!/usr/bin/env python3
"""Analyze a corpdesk ICCL sweep across any number of history policies.

Expects a sweep root produced by ``run_corpdesk_iccl_sweep.sh`` containing:
- ``sweep_summary.json`` (one object per policy run)
- one subdirectory per policy with ``summary.json`` + ``task_results.json``

Prints four tables:
1. Overall per-policy metrics with context-saturation warnings.
2. Mean reward by ``_audit.task_role`` × policy.
3. Mean reward by required event_type × policy (task may count in multiple rows).
4. Top-N per-task deltas (best-K policy minus ISO), ranked.

For reward summaries, the script prints two views side by side:
- ``fractional``: the raw task reward from the run output
- ``binary``: per-task reward mapped to 1 only when the raw reward is exactly 1, else 0

Usage:
  cd CLWebBench
  python scripts/analyze_sweep.py /path/to/2026-04-18_14-00-16_corpdesk-iccl-sweep
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DEFAULT_TASKS_PATH = ROOT_DIR / "data" / "tasks" / "corpdesk_tasks.yaml"
SATURATION_THRESHOLD = 0.97  # warn when max_prompt/max_model ratio exceeds this
REWARD_EPS = 1e-9


def _load_tasks(path: Path) -> dict[str, dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {t["task_id"]: t for t in raw}


def _task_role(task: dict) -> str:
    audit = task.get("_audit") or {}
    return str(audit.get("task_role") or "(missing_task_role)")


def _is_infeasible(task: dict) -> bool:
    for block in task.get("eval") or []:
        if block.get("evaluator") == "NoMutationEvaluator":
            return True
    return False


def _required_event_types(task: dict) -> frozenset[str]:
    found: set[str] = set()
    blocks = task.get("eval") or []
    for block in blocks:
        evaluator = block.get("evaluator")
        if evaluator == "MutationEventEvaluator":
            for req in block.get("required") or []:
                et = req.get("event_type")
                if isinstance(et, str) and et:
                    found.add(et)
            for et in block.get("event_types") or []:
                if isinstance(et, str) and et:
                    found.add(et)
        elif evaluator == "CreatedRecordSetEvaluator":
            for item in block.get("expected_creates") or []:
                matcher = item.get("matcher") or {}
                et = matcher.get("event_type")
                if isinstance(et, str) and et:
                    found.add(et)
                elif isinstance(item.get("record_type"), str) and item["record_type"]:
                    found.add(f"create_{item['record_type']}")
        elif evaluator == "NoMutationEvaluator":
            found.add("no_mutation")
    if found:
        return frozenset(found)
    for block in blocks:
        if block.get("evaluator") != "TouchedRecordScopeEvaluator":
            continue
        for et in block.get("event_types") or []:
            if isinstance(et, str) and et:
                found.add(et)
    return frozenset(found)


def _load_runs(sweep_root: Path) -> list[dict]:
    summary_path = sweep_root / "sweep_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing sweep_summary.json in {sweep_root}")
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    runs: list[dict] = []
    for entry in raw:
        label = entry.get("history_label") or entry.get("history_policy")
        run_dir = Path(entry["run_dir"])
        if not run_dir.is_absolute():
            run_dir = (sweep_root / run_dir).resolve()
        tr_path = run_dir / "task_results.json"
        if not tr_path.is_file():
            tr_path = sweep_root / run_dir.name / "task_results.json"
        if not tr_path.is_file():
            print(f"Warning: task_results.json missing for {label} at {run_dir}")
            continue
        tasks = json.loads(tr_path.read_text(encoding="utf-8"))
        rewards = {str(r["task_id"]): float(r.get("reward", 0.0)) for r in tasks if r.get("task_id")}
        task_rows = {str(r["task_id"]): r for r in tasks if r.get("task_id")}
        runs.append({"entry": entry, "label": label, "rewards": rewards, "task_rows": task_rows})
    return runs


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _binaryize_reward(value: float) -> float:
    return 1.0 if abs(float(value) - 1.0) <= REWARD_EPS else 0.0


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.4f}"


def _print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    print()
    print(title)
    print("-" * len(title))
    widths = [len(h) for h in headers]
    for row in rows:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    fmt = lambda cells: "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells))
    print(fmt(headers))
    print(fmt(["-" * w for w in widths]))
    for row in rows:
        print(fmt(row))


def _overall_table(runs: list[dict]) -> None:
    headers = [
        "policy",
        "avg_frac",
        "avg_bin",
        "final_wcr",
        "wcr_auc",
        "tokens_max",
        "tokens_limit",
        "saturation",
    ]
    rows: list[list[str]] = []
    for run in runs:
        e = run["entry"]
        max_seen = e.get("max_prompt_input_tokens_seen") or 0
        limit = e.get("max_model_input_tokens") or 0
        ratio = max_seen / limit if limit else 0.0
        warn = " <-- SATURATED" if ratio >= SATURATION_THRESHOLD else ""
        fractional_rewards = list(run["rewards"].values())
        binary_rewards = [_binaryize_reward(v) for v in fractional_rewards]
        rows.append([
            str(run["label"]),
            _fmt(_mean(fractional_rewards)),
            _fmt(_mean(binary_rewards)),
            _fmt(e.get("final_wcr")),
            _fmt(e.get("wcr_auc")),
            str(max_seen),
            str(limit),
            f"{ratio:.1%}{warn}",
        ])
    _print_table("Overall per-policy metrics", headers, rows)


def _role_event_tables(runs: list[dict], tasks_by_id: dict[str, dict], filter_ids: set[str], view_label: str) -> None:
    labels = [r["label"] for r in runs]
    rewards_by_label = {r["label"]: r["rewards"] for r in runs}

    role_frac: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    role_bin: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for tid, task in tasks_by_id.items():
        if tid not in filter_ids:
            continue
        role = _task_role(task)
        for lbl in labels:
            rmap = rewards_by_label[lbl]
            if tid in rmap:
                role_frac[role][lbl].append(rmap[tid])
                role_bin[role][lbl].append(_binaryize_reward(rmap[tid]))

    headers = (
        ["task_role"]
        + [f"frac_{l}" for l in labels]
        + [f"bin_{l}" for l in labels]
        + [f"n_{l}" for l in labels]
    )
    role_rows: list[list[str]] = []
    for role in sorted(role_frac.keys()):
        row = [role]
        row.extend(_fmt(_mean(role_frac[role].get(l, []))) for l in labels)
        row.extend(_fmt(_mean(role_bin[role].get(l, []))) for l in labels)
        row.extend(str(len(role_frac[role].get(l, []))) for l in labels)
        role_rows.append(row)
    _print_table(f"[{view_label}] Mean reward by task_role", headers, role_rows)

    task_events: dict[str, frozenset[str]] = {}
    all_events: set[str] = set()
    for tid, task in tasks_by_id.items():
        if tid not in filter_ids:
            continue
        ev = _required_event_types(task)
        task_events[tid] = ev
        all_events.update(ev)

    et_frac: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    et_bin: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for et in all_events:
        for tid, typeset in task_events.items():
            if et not in typeset:
                continue
            for lbl in labels:
                rmap = rewards_by_label[lbl]
                if tid in rmap:
                    et_frac[et][lbl].append(rmap[tid])
                    et_bin[et][lbl].append(_binaryize_reward(rmap[tid]))

    headers_et = (
        ["event_type"]
        + [f"frac_{l}" for l in labels]
        + [f"bin_{l}" for l in labels]
        + [f"n_{l}" for l in labels]
    )
    et_rows: list[list[str]] = []
    for et in sorted(et_frac.keys()):
        row = [et]
        row.extend(_fmt(_mean(et_frac[et].get(l, []))) for l in labels)
        row.extend(_fmt(_mean(et_bin[et].get(l, []))) for l in labels)
        row.extend(str(len(et_frac[et].get(l, []))) for l in labels)
        et_rows.append(row)
    _print_table(f"[{view_label}] Mean reward by event_type (task may count in multiple rows)", headers_et, et_rows)


def _drop_pattern_table(runs: list[dict], top_heavy: int = 5) -> set[str]:
    """Print per-policy history-drop statistics. Returns the union of task_ids that had any drop."""
    headers = ["policy", "n_with_drop", "total_dropped", "drop_order_range", "max_single_drop"]
    rows: list[list[str]] = []
    all_drop_ids: set[str] = set()
    for run in runs:
        rows_with_drop = [
            (r.get("order"), tid, r.get("max_dropped_history_tasks", 0))
            for tid, r in run["task_rows"].items()
            if (r.get("max_dropped_history_tasks") or 0) > 0
        ]
        rows_with_drop.sort(key=lambda x: x[0] or 0)
        all_drop_ids.update(tid for _, tid, _ in rows_with_drop)
        n = len(rows_with_drop)
        total = sum(d for _, _, d in rows_with_drop)
        orders = [o for o, _, _ in rows_with_drop if o is not None]
        order_range = f"{min(orders)}-{max(orders)}" if orders else "—"
        max_single = max((d for _, _, d in rows_with_drop), default=0)
        rows.append([run["label"], str(n), str(total), order_range, str(max_single)])
    _print_table("History-drop summary (drop = oldest records truncated to fit context)", headers, rows)

    heavy_headers = ["policy", "rank", "order", "task_id", "tokens", "retained", "dropped"]
    heavy_rows: list[list[str]] = []
    for run in runs:
        records = sorted(
            run["task_rows"].values(),
            key=lambda r: r.get("max_prompt_input_tokens_seen", 0) or 0,
            reverse=True,
        )[:top_heavy]
        for rank, r in enumerate(records, 1):
            heavy_rows.append([
                run["label"],
                str(rank),
                str(r.get("order", "—")),
                str(r.get("task_id", "—")),
                str(r.get("max_prompt_input_tokens_seen", 0)),
                str(r.get("actual_retained_tasks", 0)),
                str(r.get("max_dropped_history_tasks", 0)),
            ])
    _print_table(f"Top-{top_heavy} token-heavy tasks per policy", heavy_headers, heavy_rows)
    return all_drop_ids


def _clean_subset_table(runs: list[dict]) -> None:
    """Compare policies on the subset of tasks that had zero drops in EVERY policy."""
    if len(runs) < 2:
        return
    candidate_ids = set(runs[0]["task_rows"].keys())
    for run in runs[1:]:
        candidate_ids &= set(run["task_rows"].keys())

    clean_ids: set[str] = set()
    for tid in candidate_ids:
        if all((run["task_rows"][tid].get("max_dropped_history_tasks") or 0) == 0 for run in runs):
            clean_ids.add(tid)
    dirty_ids = candidate_ids - clean_ids

    headers = [
        "policy",
        f"clean_frac(n={len(clean_ids)})",
        f"dirty_frac(n={len(dirty_ids)})",
        "delta_frac",
        f"clean_bin(n={len(clean_ids)})",
        f"dirty_bin(n={len(dirty_ids)})",
        "delta_bin",
    ]
    rows: list[list[str]] = []
    for run in runs:
        clean_r = [run["rewards"][t] for t in clean_ids if t in run["rewards"]]
        dirty_r = [run["rewards"][t] for t in dirty_ids if t in run["rewards"]]
        clean_b = [_binaryize_reward(v) for v in clean_r]
        dirty_b = [_binaryize_reward(v) for v in dirty_r]
        c_frac = _mean(clean_r)
        d_frac = _mean(dirty_r)
        c_bin = _mean(clean_b)
        d_bin = _mean(dirty_b)
        delta_frac = f"{(c_frac - d_frac):+.4f}" if c_frac is not None and d_frac is not None else "—"
        delta_bin = f"{(c_bin - d_bin):+.4f}" if c_bin is not None and d_bin is not None else "—"
        rows.append([run["label"], _fmt(c_frac), _fmt(d_frac), delta_frac, _fmt(c_bin), _fmt(d_bin), delta_bin])
    _print_table(
        "Clean-context subset vs dirty (clean = zero drops across ALL policies — isolates signal from truncation)",
        headers, rows,
    )


def _delta_table(runs: list[dict], tasks_by_id: dict[str, dict], top_n: int) -> None:
    iso_run = next((r for r in runs if r["entry"].get("history_policy") == "iso"), None)
    if iso_run is None:
        print("\n(No ISO run found — skipping delta table.)")
        return
    best_run = max(
        (r for r in runs if r is not iso_run),
        key=lambda r: r["entry"].get("avg_reward", 0.0),
        default=None,
    )
    if best_run is None:
        return

    iso_r = iso_run["rewards"]
    best_r = best_run["rewards"]
    shared = set(iso_r) & set(best_r)
    deltas = []
    for tid in shared:
        iso_frac = iso_r[tid]
        best_frac = best_r[tid]
        iso_bin = _binaryize_reward(iso_frac)
        best_bin = _binaryize_reward(best_frac)
        deltas.append(
            (
                tid,
                best_frac - iso_frac,
                iso_frac,
                best_frac,
                best_bin - iso_bin,
                iso_bin,
                best_bin,
            )
        )
    deltas.sort(key=lambda row: row[1], reverse=True)

    headers = [
        "task_id",
        "task_role",
        f"delta_frac({best_run['label']}-ISO)",
        "ISO_frac",
        f"{best_run['label']}_frac",
        f"delta_bin({best_run['label']}-ISO)",
        "ISO_bin",
        f"{best_run['label']}_bin",
    ]

    def fmt_rows(source):
        out = []
        for tid, d_frac, iso_frac, best_frac, d_bin, iso_bin, best_bin in source:
            role = _task_role(tasks_by_id.get(tid, {}))
            out.append([
                tid,
                role,
                f"{d_frac:+.4f}",
                _fmt(iso_frac),
                _fmt(best_frac),
                f"{d_bin:+.4f}",
                _fmt(iso_bin),
                _fmt(best_bin),
            ])
        return out

    _print_table(
        f"Top {top_n} tasks benefiting most from history ({best_run['label']} vs ISO)",
        headers,
        fmt_rows(deltas[:top_n]),
    )
    _print_table(
        f"Top {top_n} tasks regressing under history ({best_run['label']} vs ISO)",
        headers,
        fmt_rows(list(reversed(deltas))[:top_n]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_root", type=Path)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--feasible-only", action="store_true")
    parser.add_argument("--infeasible-only", action="store_true")
    parser.add_argument("--top-delta", type=int, default=10)
    args = parser.parse_args()

    sweep_root = args.sweep_root.expanduser().resolve()
    tasks_by_id = _load_tasks(args.tasks.expanduser().resolve())
    runs = _load_runs(sweep_root)
    if not runs:
        raise SystemExit("No runs found in sweep_summary.json")

    infeasible_ids = {tid for tid, t in tasks_by_id.items() if _is_infeasible(t)}
    all_ids = set(tasks_by_id.keys())
    feasible_ids = all_ids - infeasible_ids

    print(f"Sweep root: {sweep_root}")
    print(f"Tasks YAML: {args.tasks.expanduser().resolve()}")
    print(f"Policies: {', '.join(r['label'] for r in runs)}")
    print(f"Total tasks: {len(tasks_by_id)}  (feasible: {len(feasible_ids)}, infeasible: {len(infeasible_ids)})")

    _overall_table(runs)
    _drop_pattern_table(runs)
    _clean_subset_table(runs)

    if args.feasible_only:
        views = [("FEASIBLE ONLY", feasible_ids)]
    elif args.infeasible_only:
        views = [("INFEASIBLE ONLY", infeasible_ids)]
    else:
        views = [("ALL TASKS", all_ids), ("FEASIBLE ONLY", feasible_ids), ("INFEASIBLE ONLY", infeasible_ids)]

    for label, ids in views:
        if not ids:
            continue
        _role_event_tables(runs, tasks_by_id, ids, label)

    _delta_table(runs, tasks_by_id, args.top_delta)


if __name__ == "__main__":
    main()
