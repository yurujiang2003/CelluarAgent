#!/usr/bin/env python3
"""Split the Terminal-Bench-2 test pool deterministically into val/test
sub-pools, written as standalone JSONL files in a sibling directory.

Default: 20/80 split (val=18, test=70 out of 88) with seed=12345. The split
is purely a deterministic shuffle of task_ids — no signal from any eval
results is used. The two output files share the schema of the source
``test_instances.jsonl`` and can be loaded by ``terminal_bench_2.env``
through the existing ``TB2_LOCAL_DATASET`` / ``TB2_SPLIT`` env-var hooks
without any further code changes.

Usage:
    python environment/tasks/terminal_bench_2/scripts/split_tb2_dataset.py
    python ... --val-frac 0.5 --seed 0 --out-dir data/eval_split_50_50
    python ... --force                     # overwrite existing files

After running, the standard cross-distribution fewshots / single-eval
launcher pattern is::

    export TB2_LOCAL_DATASET=environment/tasks/terminal_bench_2/data/eval_split
    export TB2_SPLIT=test
    # adapter / runner now sees only the 70 held-out tasks.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DEFAULT_SOURCE = Path("environment/tasks/terminal_bench_2/data/test_instances.jsonl")
DEFAULT_OUT_DIR = Path("environment/tasks/terminal_bench_2/data/eval_split")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                   help="Full TB-2 test JSONL to split.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="Destination directory for val_instances.jsonl + test_instances.jsonl.")
    p.add_argument("--seed", type=int, default=12345, help="Shuffle seed (default: 12345).")
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="Fraction of tasks routed to val (default: 0.2).")
    p.add_argument("--force", action="store_true", help="Overwrite existing output files.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not (0.0 < args.val_frac < 1.0):
        raise SystemExit(f"ERROR: --val-frac must be in (0, 1), got {args.val_frac}")
    if not args.source.is_file():
        raise SystemExit(f"ERROR: source not found: {args.source}")

    rows = []
    with args.source.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"ERROR: source is empty: {args.source}")

    task_ids = [r["task_id"] for r in rows]
    rng = random.Random(args.seed)
    shuffled = list(task_ids)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * args.val_frac))
    val_ids = sorted(shuffled[:n_val])
    test_ids = sorted(shuffled[n_val:])

    if not val_ids or not test_ids:
        raise SystemExit(
            f"ERROR: split produced empty pool (val={len(val_ids)}, test={len(test_ids)}). "
            f"Adjust --val-frac or check the source size."
        )

    by_id = {r["task_id"]: r for r in rows}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val_path = args.out_dir / "val_instances.jsonl"
    test_path = args.out_dir / "test_instances.jsonl"
    if not args.force:
        for p in (val_path, test_path):
            if p.exists():
                raise SystemExit(
                    f"ERROR: {p} already exists. Pass --force to overwrite."
                )

    with val_path.open("w", encoding="utf-8") as vf:
        for tid in val_ids:
            vf.write(json.dumps(by_id[tid], ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as tf:
        for tid in test_ids:
            tf.write(json.dumps(by_id[tid], ensure_ascii=False) + "\n")

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "source": str(args.source),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "n_total": len(rows),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "val_ids": val_ids,
        "test_ids": test_ids,
    }, indent=2))

    print(f"Wrote {val_path}  ({len(val_ids)} tasks)")
    print(f"Wrote {test_path} ({len(test_ids)} tasks)")
    print(f"Wrote {manifest_path}")
    print()
    print(f"To consume in the runner:")
    print(f"  export TB2_LOCAL_DATASET={args.out_dir}")
    print(f"  export TB2_SPLIT=test    # 70-task held-out evaluation pool")


if __name__ == "__main__":
    main()
