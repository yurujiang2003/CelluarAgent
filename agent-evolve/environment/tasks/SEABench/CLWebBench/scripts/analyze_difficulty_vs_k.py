#!/usr/bin/env python3
"""
Difficulty-stratified context-length analysis.

For each task, use the ISO reward as a difficulty proxy, bucket tasks into
tiers, and compare how avg reward changes across k values.

Usage:
    python analyze_difficulty_vs_k.py <sweep_dir> [options]

    <sweep_dir>  Directory produced by a k-sweep run (contains ISO sub-dir
                 and one or more k=N sub-dirs, each with per-task
                 task_result.json files).

Options:
    --tiers N        Number of difficulty tiers (default: 3).
    --metric NAME    Field from task_result.json to average (default: reward).
    --iso-label STR  history_label value used to identify the ISO baseline
                     (default: ISO).
    --out PATH       Save the tier table to a CSV file at this path.
    --no-print       Suppress console output (useful when --out is set).
"""

import argparse
import csv
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _load_run_results(run_dir: Path, metric: str) -> dict[str, float]:
    """Return {task_id: metric_value} for all tasks in a single run directory."""
    results = {}
    for task_dir in sorted(run_dir.iterdir()):
        result_file = task_dir / "task_result.json"
        if not result_file.is_file():
            continue
        data = json.loads(result_file.read_text())
        task_id = data.get("task_id")
        value = data.get(metric)
        if task_id is not None and value is not None:
            results[task_id] = float(value)
    return results


def _load_run_summary(run_dir: Path) -> dict:
    """Return the summary dict for a run (summary.json or task_results.json)."""
    for name in ("summary.json", "task_results.json"):
        f = run_dir / name
        if f.is_file():
            data = json.loads(f.read_text())
            if isinstance(data, list):
                return data[0] if data else {}
            return data
    return {}


def _find_runs(sweep_dir: Path) -> list[dict]:
    """
    Discover all run sub-directories inside sweep_dir.

    Each entry: {
        "dir": Path,
        "history_label": str,
        "history_k": int,
        "history_policy": str,
    }
    """
    runs = []
    for sub in sorted(sweep_dir.iterdir()):
        if not sub.is_dir():
            continue
        summary = _load_run_summary(sub)
        if not summary:
            continue
        runs.append({
            "dir": sub,
            "history_label": summary.get("history_label", sub.name),
            "history_k": int(summary.get("history_k", 0)),
            "history_policy": summary.get("history_policy", ""),
        })
    return runs


# ---------------------------------------------------------------------------
# Tier assignment
# ---------------------------------------------------------------------------

def _assign_tiers(iso_rewards: dict[str, float], n_tiers: int) -> dict[str, int]:
    """
    Assign a 0-indexed tier to each task based on ISO reward percentile.

    Tier 0 = hardest (lowest ISO reward), Tier n_tiers-1 = easiest.
    Tasks are split as evenly as possible by sorted rank.
    """
    sorted_tasks = sorted(iso_rewards, key=lambda t: iso_rewards[t])
    n = len(sorted_tasks)
    tier_of = {}
    for rank, task_id in enumerate(sorted_tasks):
        tier = min(int(rank * n_tiers / n), n_tiers - 1)
        tier_of[task_id] = tier
    return tier_of


def _tier_label(tier_idx: int, n_tiers: int) -> str:
    if n_tiers == 3:
        return ["Hard (low ISO)", "Medium", "Easy (high ISO)"][tier_idx]
    if n_tiers == 2:
        return ["Hard", "Easy"][tier_idx]
    return f"Tier {tier_idx + 1}"


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(sweep_dir: Path, n_tiers: int, metric: str, iso_label: str):
    """
    Returns:
        runs_ordered: list of run dicts sorted by history_k
        tier_table:   {tier_idx: {history_label: avg_metric}}
        tier_counts:  {tier_idx: n_tasks}
        tier_iso_avg: {tier_idx: avg_iso_metric}
    """
    runs = _find_runs(sweep_dir)
    if not runs:
        sys.exit(f"No valid run sub-directories found in {sweep_dir}")

    # Identify ISO baseline
    iso_runs = [r for r in runs if r["history_label"] == iso_label]
    if not iso_runs:
        iso_runs = [r for r in runs if r["history_policy"] == "iso"]
    if not iso_runs:
        sys.exit(
            f"Cannot find ISO baseline (history_label={iso_label!r}) in {sweep_dir}. "
            "Use --iso-label to override."
        )
    iso_run = iso_runs[0]

    iso_results = _load_run_results(iso_run["dir"], metric)
    if not iso_results:
        sys.exit(f"No task results found in ISO run dir: {iso_run['dir']}")

    tier_of = _assign_tiers(iso_results, n_tiers)

    # Sort all runs by history_k, ISO first
    runs_ordered = sorted(
        runs,
        key=lambda r: (0 if r["history_label"] == iso_label else 1, r["history_k"]),
    )

    # Build tier table
    tier_table: dict[int, dict[str, float]] = {t: {} for t in range(n_tiers)}
    tier_counts: dict[int, int] = {t: 0 for t in range(n_tiers)}

    for run in runs_ordered:
        results = _load_run_results(run["dir"], metric)
        label = run["history_label"]
        tier_sums = {t: 0.0 for t in range(n_tiers)}
        tier_ns = {t: 0 for t in range(n_tiers)}
        for task_id, value in results.items():
            tier = tier_of.get(task_id)
            if tier is None:
                continue
            tier_sums[tier] += value
            tier_ns[tier] += 1
        for t in range(n_tiers):
            if tier_ns[t] > 0:
                tier_table[t][label] = tier_sums[t] / tier_ns[t]
        if run["history_label"] == iso_label:
            for t in range(n_tiers):
                tier_counts[t] = tier_ns[t]

    tier_iso_avg = {t: tier_table[t].get(iso_label, float("nan")) for t in range(n_tiers)}

    return runs_ordered, tier_table, tier_counts, tier_iso_avg


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "   N/A"
    return f"{v:6.4f}"


def print_table(
    runs_ordered: list[dict],
    tier_table: dict,
    tier_counts: dict,
    tier_iso_avg: dict,
    n_tiers: int,
    metric: str,
):
    labels = [r["history_label"] for r in runs_ordered]
    # deduplicate while preserving order
    seen = set()
    col_labels = []
    for lbl in labels:
        if lbl not in seen:
            col_labels.append(lbl)
            seen.add(lbl)

    col_w = 10
    header_tier = "Difficulty Tier"
    header_n = "N tasks"
    header_iso = "ISO avg"

    # header
    row_fmt = f"{{:<28}}  {{:>8}}  {{:>8}}  " + "  ".join([f"{{:>{col_w}}}"] * len(col_labels))
    print(f"\n{'─'*80}")
    print(f"  Difficulty × Context-Length Analysis   metric={metric}")
    print(f"{'─'*80}")
    print(row_fmt.format(header_tier, header_n, header_iso, *col_labels))
    print("  " + "─" * 76)

    for t in range(n_tiers):
        label = _tier_label(t, n_tiers)
        n = tier_counts.get(t, 0)
        iso_avg = _fmt(tier_iso_avg.get(t))
        vals = [_fmt(tier_table[t].get(lbl)) for lbl in col_labels]
        print(row_fmt.format(label, n, iso_avg, *vals))

    print(f"{'─'*80}\n")

    # delta vs ISO
    iso_label = col_labels[0]
    if len(col_labels) > 1:
        print("  Δ vs ISO (positive = context helps):")
        delta_fmt = f"{{:<28}}  " + "  ".join([f"{{:>{col_w}}}"] * (len(col_labels) - 1))
        print(delta_fmt.format("Tier", *col_labels[1:]))
        print("  " + "─" * 60)
        for t in range(n_tiers):
            iso_val = tier_table[t].get(iso_label)
            deltas = []
            for lbl in col_labels[1:]:
                v = tier_table[t].get(lbl)
                if iso_val is not None and v is not None:
                    deltas.append(f"{v - iso_val:+7.4f}")
                else:
                    deltas.append("    N/A")
            print(delta_fmt.format(_tier_label(t, n_tiers), *deltas))
        print()


def save_csv(
    path: Path,
    runs_ordered: list[dict],
    tier_table: dict,
    tier_counts: dict,
    tier_iso_avg: dict,
    n_tiers: int,
    metric: str,
):
    labels = []
    seen = set()
    for r in runs_ordered:
        lbl = r["history_label"]
        if lbl not in seen:
            labels.append(lbl)
            seen.add(lbl)

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tier_idx", "tier_label", "n_tasks", "iso_avg_" + metric] + labels)
        for t in range(n_tiers):
            row = [
                t,
                _tier_label(t, n_tiers),
                tier_counts.get(t, 0),
                tier_iso_avg.get(t, ""),
            ] + [tier_table[t].get(lbl, "") for lbl in labels]
            writer.writerow(row)
    print(f"Saved tier table to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dir", type=Path, help="Sweep result directory")
    parser.add_argument("--tiers", type=int, default=3, metavar="N", help="Number of difficulty tiers (default: 3)")
    parser.add_argument("--metric", default="reward", help="task_result.json field to analyze (default: reward)")
    parser.add_argument("--iso-label", default="ISO", help="history_label identifying the ISO baseline (default: ISO)")
    parser.add_argument("--out", type=Path, default=None, metavar="PATH", help="Save tier table CSV to this path")
    parser.add_argument("--no-print", action="store_true", help="Suppress console output")
    args = parser.parse_args()

    if not args.sweep_dir.is_dir():
        sys.exit(f"Not a directory: {args.sweep_dir}")

    runs_ordered, tier_table, tier_counts, tier_iso_avg = analyze(
        args.sweep_dir, args.tiers, args.metric, args.iso_label
    )

    if not args.no_print:
        print_table(runs_ordered, tier_table, tier_counts, tier_iso_avg, args.tiers, args.metric)

    if args.out:
        save_csv(args.out, runs_ordered, tier_table, tier_counts, tier_iso_avg, args.tiers, args.metric)


if __name__ == "__main__":
    main()
