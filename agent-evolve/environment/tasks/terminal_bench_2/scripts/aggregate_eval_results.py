#!/usr/bin/env python3
"""Post-hoc val/test aggregation for a TB-2 checkpoint-eval run.

Reads ``monitor/raw_logs/<run_group>/<checkpoint>/<task_id>/summary.json``
produced by ``run_terminal_bench_2_eval_checkpoints.sh``, deterministically
splits the task pool into val/test, picks the checkpoint with the highest
val pass-count, and reports its corresponding test pass-count.

Usage:
    python environment/tasks/terminal_bench_2/scripts/aggregate_eval_results.py \\
        --run-group tb2_checkpoint_eval_<model>_<train>_<ts>

    # Custom split:
    python ...aggregate_eval_results.py --run-group <rg> --seed 0 --val-frac 0.5

Outputs:
    monitor/raw_logs/<run_group>/aggregate_summary.json
    monitor/raw_logs/<run_group>/val_test_split.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

PASS_THRESHOLD = 0.99


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-group", required=True,
                   help="Run group name (directory under monitor/raw_logs/)")
    p.add_argument("--logs-root", default="monitor/raw_logs",
                   help="Root for raw logs (default: monitor/raw_logs)")
    p.add_argument("--task-ids-file", default=None,
                   help="Path to task_id list (default: <run_group>/tb2_test_ids.txt)")
    p.add_argument("--seed", type=int, default=12345,
                   help="Shuffle seed for val/test split (default: 12345)")
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="Val fraction of total task pool (default: 0.2)")
    p.add_argument("--baseline-checkpoint", default=None,
                   help="Checkpoint name to treat as baseline (default: lexicographically first)")
    return p.parse_args()


def load_score(p: Path) -> float:
    try:
        d = json.loads(p.read_text())
        return float(d.get("score") or 0)
    except Exception:
        return 0.0


def build_matrix(run_group_dir: Path) -> dict[str, dict[str, float]]:
    matrix: dict[str, dict[str, float]] = defaultdict(dict)
    for ckpt_dir in sorted(p for p in run_group_dir.iterdir() if p.is_dir()):
        for task_dir in ckpt_dir.iterdir():
            if not task_dir.is_dir():
                continue
            sj = task_dir / "summary.json"
            if sj.exists():
                matrix[ckpt_dir.name][task_dir.name] = load_score(sj)
    return matrix


def split_ids(task_ids: list[str], seed: int, val_frac: float) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    shuffled = list(task_ids)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_frac))
    return sorted(shuffled[:n_val]), sorted(shuffled[n_val:])


def pass_count(scores_by_task: dict[str, float], ids: list[str]) -> int:
    return sum(1 for tid in ids if scores_by_task.get(tid, 0) >= PASS_THRESHOLD)


def main() -> None:
    args = parse_args()

    if not (0.0 < args.val_frac < 1.0):
        raise SystemExit(f"ERROR: --val-frac must be in (0, 1), got {args.val_frac}")

    run_group_dir = Path(args.logs_root) / args.run_group
    if not run_group_dir.is_dir():
        raise SystemExit(f"ERROR: run group dir not found: {run_group_dir}")

    # Task-ID file resolution priority:
    #   1. Explicit --task-ids-file (caller override)
    #   2. Canonical repo manifest (the locked task ordering used by the
    #      paper's `docs/tb2_val_test_split_seed12345.json`). Lives at a
    #      fixed path so all aggregations across runs/agents reproduce the
    #      same val/test split deterministically.
    #   3. Per-run tb2_test_ids.txt (legacy fallback). NOTE: reorganize
    #      scripts may write this in alphabetical order, which differs
    #      from the canonical natural ordering and will produce a
    #      DIFFERENT shuffle output even with the same seed.
    if args.task_ids_file:
        task_ids_path = Path(args.task_ids_file)
    else:
        # Canonical manifest sits next to this script. Tracked in git so
        # all aggregations across machines / agents reproduce the SAME
        # val/test split deterministically (the runtime ``data/`` dir is
        # gitignored, so we cannot stash it there).
        canonical_path = Path(__file__).resolve().parent / "canonical_task_order.txt"
        per_run_path = run_group_dir / "tb2_test_ids.txt"
        if canonical_path.exists():
            task_ids_path = canonical_path
        else:
            task_ids_path = per_run_path
    if not task_ids_path.exists():
        raise SystemExit(f"ERROR: task ids file not found: {task_ids_path}")

    task_ids = [l.strip() for l in task_ids_path.read_text().splitlines() if l.strip()]
    if not task_ids:
        raise SystemExit(f"ERROR: empty task list at {task_ids_path}")

    # Drift check: if a per-run tb2_test_ids.txt exists alongside, warn
    # when its task SET differs from canonical (ordering differences are
    # fine — only set membership matters once we use canonical ordering).
    per_run_path = run_group_dir / "tb2_test_ids.txt"
    if per_run_path.exists() and per_run_path != task_ids_path:
        per_run_set = {
            l.strip() for l in per_run_path.read_text().splitlines() if l.strip()
        }
        canonical_set = set(task_ids)
        if per_run_set != canonical_set:
            print(
                f"WARNING: per-run task set ({len(per_run_set)} tasks) differs "
                f"from canonical ({len(canonical_set)} tasks). Aggregation will use "
                f"canonical; tasks only in per-run will be ignored. "
                f"only_in_per_run={sorted(per_run_set - canonical_set)[:5]}, "
                f"only_in_canonical={sorted(canonical_set - per_run_set)[:5]}"
            )

    matrix = build_matrix(run_group_dir)
    if not matrix:
        raise SystemExit(f"ERROR: no checkpoint summaries found under {run_group_dir}")

    checkpoints = sorted(matrix.keys())
    val_ids, test_ids = split_ids(task_ids, seed=args.seed, val_frac=args.val_frac)
    if not val_ids or not test_ids:
        raise SystemExit(
            f"ERROR: split produced empty pool (val={len(val_ids)}, test={len(test_ids)}). "
            f"Need both non-empty; adjust --val-frac or task pool size."
        )

    val_pass: dict[str, int] = {}
    test_pass: dict[str, int] = {}
    full_pass: dict[str, int] = {}
    for ckpt in checkpoints:
        sc = matrix[ckpt]
        val_pass[ckpt] = pass_count(sc, val_ids)
        test_pass[ckpt] = pass_count(sc, test_ids)
        full_pass[ckpt] = pass_count(sc, task_ids)

    if args.baseline_checkpoint:
        baseline_ckpt = args.baseline_checkpoint
    else:
        # Prefer the canonical pre-evolve snapshot; fall back to first lexicographically.
        for cand in ("0000_initial",):
            if cand in val_pass:
                baseline_ckpt = cand
                break
        else:
            initial_like = [c for c in checkpoints if "initial" in c.lower()]
            baseline_ckpt = initial_like[0] if initial_like else checkpoints[0]
    if baseline_ckpt not in val_pass:
        raise SystemExit(f"ERROR: baseline checkpoint not found: {baseline_ckpt}")

    best_ckpt = max(val_pass, key=lambda k: val_pass[k])

    final = {
        "baseline_checkpoint": baseline_ckpt,
        "baseline_val_pass": val_pass[baseline_ckpt],
        "baseline_test_pass": test_pass[baseline_ckpt],
        "baseline_full_pass": full_pass[baseline_ckpt],
        "best_val_checkpoint": best_ckpt,
        "best_val_pass": val_pass[best_ckpt],
        "reported_test_pass": test_pass[best_ckpt],
        "best_full_pass": full_pass[best_ckpt],
        "val_gain": val_pass[best_ckpt] - val_pass[baseline_ckpt],
        "test_gain": test_pass[best_ckpt] - test_pass[baseline_ckpt],
        "full_gain": full_pass[best_ckpt] - full_pass[baseline_ckpt],
    }

    split_path = run_group_dir / "val_test_split.json"
    split_path.write_text(json.dumps({
        "seed": args.seed,
        "val_frac": args.val_frac,
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "val_ids": val_ids,
        "test_ids": test_ids,
    }, indent=2))

    n_val = len(val_ids)
    n_test = len(test_ids)
    n_full = len(task_ids)
    checkpoint_rows = [
        {
            "checkpoint": ckpt,
            "val_pass": val_pass[ckpt],
            "val_rate": round(val_pass[ckpt] / n_val, 6),
            "test_pass": test_pass[ckpt],
            "test_rate": round(test_pass[ckpt] / n_test, 6),
            "full_pass": full_pass[ckpt],
            "full_rate": round(full_pass[ckpt] / n_full, 6),
            "is_baseline": ckpt == baseline_ckpt,
            "is_best_val": ckpt == best_ckpt,
        }
        for ckpt in checkpoints
    ]

    summary_path = run_group_dir / "aggregate_summary.json"
    summary_path.write_text(json.dumps({
        "run_group": args.run_group,
        "pass_threshold": PASS_THRESHOLD,
        "split": {
            "seed": args.seed,
            "val_frac": args.val_frac,
            "n_val": n_val,
            "n_test": n_test,
        },
        "checkpoints": checkpoints,
        "checkpoint_rows": checkpoint_rows,
        "val_pass": val_pass,
        "test_pass": test_pass,
        "full_pass": full_pass,
        "final": final,
    }, indent=2))

    print()
    print("══════════════════════════════════════════════════════════")
    print(f"  TB-2 POST-HOC AGGREGATION (run_group: {args.run_group})")
    print("══════════════════════════════════════════════════════════")
    print(f"  Split: seed={args.seed}, val_frac={args.val_frac}")
    print(f"  Pool : val={n_val}, test={n_test}, full={n_full}")
    print()
    print(f"  {'checkpoint':<28} | {'val':>10} | {'test':>10} | {'full':>10}")
    print(f"  {'-'*28} | {'-'*10} | {'-'*10} | {'-'*10}")
    for ckpt in checkpoints:
        v = val_pass[ckpt]
        t = test_pass[ckpt]
        f = full_pass[ckpt]
        marker = "  ← best_val" if ckpt == best_ckpt else ""
        print(
            f"  {ckpt:<28} | "
            f"{v:>3}/{n_val:<3} ({100*v/n_val:>4.1f}%) | "
            f"{t:>3}/{n_test:<3} ({100*t/n_test:>4.1f}%) | "
            f"{f:>3}/{n_full:<3} ({100*f/n_full:>4.1f}%)"
            f"{marker}"
        )
    print()
    print(f"  Baseline checkpoint  : {baseline_ckpt}")
    print(f"  Best-val checkpoint  : {best_ckpt}")
    print(f"  Reported test pass   : {final['reported_test_pass']}/{n_test} "
          f"({100*final['reported_test_pass']/n_test:.1f}%)")
    print(f"  Test gain vs baseline: {final['test_gain']:+d} "
          f"({100*final['test_gain']/n_test:+.1f}%)")
    print()
    print(f"  Outputs:")
    print(f"    {summary_path}")
    print(f"    {split_path}")
    print("══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
