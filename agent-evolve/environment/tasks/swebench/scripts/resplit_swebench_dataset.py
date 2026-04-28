#!/usr/bin/env python3
"""Re-split the local SWE-Bench dataset into train / test (in-domain) /
val / OOD test / OOD val.

Motivation
----------
We already have 100 train + 100 test disjoint rows from ``SWE-Bench_Lite``
test split, with all 200 Docker images pulled. This script reuses them as
the new **train** set (200), downloads the remaining 100 Lite test rows as
the new **in-domain test** set, samples 100 from ``SWE-Bench_Verified`` as
the **OOD test** set, and carves small ``val`` / ``ood_val`` subsets.

Outputs (under ``<swebench>/data/`` by default)
    train_instances.jsonl        200  (union of old train + old test)
    test_instances.jsonl         100  (Lite test minus those 200)
    val_instances.jsonl           50  (first N of test, deterministic)
    ood_test_instances.jsonl     100  (Verified test, random sample)
    ood_val_instances.jsonl       50  (first N of ood_test)
    manifest.json                refreshed
    *.bak                        backups of the files we overwrite

Usage (from agent-evolve/):
    python environment/tasks/swebench/scripts/resplit_swebench_dataset.py

    # Non-default sizes / seed:
    python environment/tasks/swebench/scripts/resplit_swebench_dataset.py \
        --val-size 50 --ood-size 100 --ood-val-size 50 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SWEBENCH_TASK_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = SWEBENCH_TASK_DIR / "data"

LITE_PATH = "princeton-nlp/SWE-Bench_Lite"
VERIFIED_PATH = "princeton-nlp/SWE-Bench_Verified"
LITE_SPLIT = "test"
VERIFIED_SPLIT = "test"


# ---------------------------------------------------------------------------
# Proxy helpers (mirror prepare_swebench_dataset.py so `huggingface_hub`
# doesn't trip on bare `host:port` or `socks://` proxy URLs).
# ---------------------------------------------------------------------------

def _normalize_proxy_env_for_httpx() -> None:
    keys = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
            "http_proxy", "https_proxy", "all_proxy")
    for key in keys:
        raw = os.environ.get(key)
        if not raw:
            continue
        val = raw.strip()
        if not val or val.lower() in ("no", "none", "false", "off", "disable", "direct"):
            continue
        if val.lower().startswith("socks://"):
            os.environ[key] = f"socks5h://{val.split('://', 1)[1].rstrip('/')}"
            continue
        if "://" in val:
            continue
        if val.startswith("[") and "]:" in val:
            os.environ[key] = f"http://{val}"
            continue
        if val.count(":") == 1 and re.match(r"^[^/\s]+:\d+$", val):
            os.environ[key] = f"http://{val}"


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _backup(path: Path) -> None:
    if not path.exists():
        return
    bak = path.with_suffix(path.suffix + ".bak")
    bak.write_bytes(path.read_bytes())
    print(f"  Backup: {path.name} -> {bak.name}")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_hf_split(dataset_path: str, split: str) -> list[dict]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    print(f"  Loading {dataset_path} split={split} from HuggingFace ...")
    ds = load_dataset(dataset_path, split=split)
    rows = list(ds)
    print(f"    {len(rows)} instances.")
    return rows


# ---------------------------------------------------------------------------
# Main reorganization
# ---------------------------------------------------------------------------

def main() -> None:
    _normalize_proxy_env_for_httpx()

    parser = argparse.ArgumentParser(
        description="Re-split the local SWE-Bench dataset (train/test/val + OOD).",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Data directory. Default: <swebench task>/data/",
    )
    parser.add_argument("--val-size", type=int, default=50,
                        help="Size of the in-domain validation subset (drawn from test). Default: 50")
    parser.add_argument("--ood-size", type=int, default=100,
                        help="Size of the OOD test set (from SWE-Bench_Verified). Default: 100")
    parser.add_argument("--ood-val-size", type=int, default=50,
                        help="Size of the OOD validation subset (drawn from OOD test). Default: 50")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for sampling. Default: 42")
    parser.add_argument(
        "--fresh-train", action="store_true",
        help="Ignore existing local train/test and resample a fresh 200-row train set "
             "from SWE-Bench_Lite test split.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    old_train_path = data_dir / "train_instances.jsonl"
    old_test_path = data_dir / "test_instances.jsonl"

    # ------------------------------------------------------------------
    # Step 1: determine the new train set (200 rows from Lite test).
    # ------------------------------------------------------------------
    old_train = _read_jsonl(old_train_path)
    old_test = _read_jsonl(old_test_path)
    reuse_existing = (
        not args.fresh_train
        and len(old_train) > 0
        and len(old_test) > 0
    )

    print("\n=== Step 1 — new train (200) ===")
    new_train: list[dict] = []
    lite_pool: list[dict] | None = None

    if reuse_existing:
        seen: set[str] = set()
        for row in old_train + old_test:
            iid = row["instance_id"]
            if iid not in seen:
                new_train.append(row)
                seen.add(iid)
        print(f"  Reused existing local rows: {len(old_train)} train + {len(old_test)} test "
              f"-> {len(new_train)} unique (new train).")
        if len(new_train) != 200:
            print(f"  WARNING: expected 200 merged rows, got {len(new_train)}. "
                  f"Proceeding but you may want --fresh-train.", file=sys.stderr)
    else:
        lite_pool = _load_hf_split(LITE_PATH, LITE_SPLIT)
        rng_tr = random.Random(args.seed)
        if len(lite_pool) < 200:
            print(f"ERROR: Lite test pool has only {len(lite_pool)} rows (<200).", file=sys.stderr)
            sys.exit(1)
        new_train = rng_tr.sample(lite_pool, 200)
        print(f"  Sampled {len(new_train)} rows from {LITE_PATH}/{LITE_SPLIT} (seed={args.seed}).")

    train_ids = {r["instance_id"] for r in new_train}

    # ------------------------------------------------------------------
    # Step 2: new in-domain test = (Lite test) \ train_ids.
    # ------------------------------------------------------------------
    print("\n=== Step 2 — new in-domain test (remainder of Lite test) ===")
    if lite_pool is None:
        lite_pool = _load_hf_split(LITE_PATH, LITE_SPLIT)
    remainder = [r for r in lite_pool if r["instance_id"] not in train_ids]
    print(f"  Lite test pool = {len(lite_pool)}; remainder after removing train = {len(remainder)}.")

    # Deterministic ordering so val is a stable prefix.
    rng_te = random.Random(args.seed + 1)
    rng_te.shuffle(remainder)
    new_test = remainder  # 100 expected

    # ------------------------------------------------------------------
    # Step 3: val = first N of test.
    # ------------------------------------------------------------------
    print("\n=== Step 3 — in-domain validation subset ===")
    val_n = min(args.val_size, len(new_test))
    if val_n != args.val_size:
        print(f"  WARNING: requested val-size={args.val_size}, using {val_n} (capped by test size).",
              file=sys.stderr)
    new_val = new_test[:val_n]
    print(f"  val = first {val_n} of test (subset).")

    # ------------------------------------------------------------------
    # Step 4: OOD test = sample from Verified test.
    # ------------------------------------------------------------------
    print("\n=== Step 4 — OOD test (SWE-Bench_Verified) ===")
    verified_pool = _load_hf_split(VERIFIED_PATH, VERIFIED_SPLIT)
    if len(verified_pool) < args.ood_size:
        print(f"ERROR: Verified test has only {len(verified_pool)} rows (< {args.ood_size}).",
              file=sys.stderr)
        sys.exit(1)
    rng_ood = random.Random(args.seed + 2)
    new_ood_test = rng_ood.sample(verified_pool, args.ood_size)
    print(f"  Sampled {len(new_ood_test)} rows from {VERIFIED_PATH}/{VERIFIED_SPLIT} "
          f"(seed={args.seed + 2}).")

    # ------------------------------------------------------------------
    # Step 5: OOD val = first N of OOD test.
    # ------------------------------------------------------------------
    print("\n=== Step 5 — OOD validation subset ===")
    ood_val_n = min(args.ood_val_size, len(new_ood_test))
    if ood_val_n != args.ood_val_size:
        print(f"  WARNING: requested ood-val-size={args.ood_val_size}, using {ood_val_n} "
              f"(capped by ood-size).", file=sys.stderr)
    new_ood_val = new_ood_test[:ood_val_n]
    print(f"  ood_val = first {ood_val_n} of ood_test (subset).")

    # ------------------------------------------------------------------
    # Step 6: back up old files, write new ones.
    # ------------------------------------------------------------------
    print("\n=== Step 6 — writing files ===")
    for p in (old_train_path, old_test_path, data_dir / "manifest.json",
              data_dir / "val_instances.jsonl",
              data_dir / "ood_test_instances.jsonl",
              data_dir / "ood_val_instances.jsonl"):
        _backup(p)

    files: dict[str, list[dict]] = {
        "train_instances.jsonl": new_train,
        "test_instances.jsonl": new_test,
        "val_instances.jsonl": new_val,
        "ood_test_instances.jsonl": new_ood_test,
        "ood_val_instances.jsonl": new_ood_val,
    }
    for name, rows in files.items():
        path = data_dir / name
        _write_jsonl(path, rows)
        print(f"  Wrote {len(rows):>4d} rows -> {name}")

    # ------------------------------------------------------------------
    # Step 7: manifest.
    # ------------------------------------------------------------------
    def _group(rows: list[dict], subset: str, split: str, dataset_path: str,
               pool_size: int | None, parent: str | None = None) -> dict[str, Any]:
        g: dict[str, Any] = {
            "subset": subset,
            "split": split,
            "dataset_path": dataset_path,
            "sample_size": len(rows),
            "instance_ids": [r["instance_id"] for r in rows],
        }
        if pool_size is not None:
            g["total_available_in_pool"] = pool_size
        if parent is not None:
            g["subset_of"] = parent
        return g

    manifest: dict[str, Any] = {
        "train": _group(new_train, "lite", LITE_SPLIT, LITE_PATH,
                        len(lite_pool) if lite_pool else None),
        "test": _group(new_test, "lite", LITE_SPLIT, LITE_PATH,
                       len(lite_pool) if lite_pool else None),
        "val": _group(new_val, "lite", LITE_SPLIT, LITE_PATH,
                      len(lite_pool) if lite_pool else None,
                      parent="test"),
        "ood_test": _group(new_ood_test, "verified", VERIFIED_SPLIT, VERIFIED_PATH,
                           len(verified_pool)),
        "ood_val": _group(new_ood_val, "verified", VERIFIED_SPLIT, VERIFIED_PATH,
                          len(verified_pool),
                          parent="ood_test"),
        "reused_existing_train_test": reuse_existing,
        "seed": args.seed,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    print(f"  Wrote manifest -> manifest.json")

    # ------------------------------------------------------------------
    # Final check: disjointness.
    # ------------------------------------------------------------------
    def _ids(rows: list[dict]) -> set[str]:
        return {r["instance_id"] for r in rows}

    assert _ids(new_train).isdisjoint(_ids(new_test)), "train and test overlap!"
    assert _ids(new_val).issubset(_ids(new_test)), "val is not a subset of test!"
    assert _ids(new_ood_val).issubset(_ids(new_ood_test)), "ood_val is not a subset of ood_test!"
    # Cross-family: Lite and Verified IDs may collide (same repo__PR) — we do *not* require
    # train/test vs ood_* to be disjoint by ID, since they come from different datasets.

    print("\nDone. Summary:")
    print(f"  train    : {len(new_train):>4d}  ({LITE_PATH} / {LITE_SPLIT})")
    print(f"  test     : {len(new_test):>4d}  (in-domain, {LITE_PATH} / {LITE_SPLIT})")
    print(f"  val      : {len(new_val):>4d}  (subset of test)")
    print(f"  ood_test : {len(new_ood_test):>4d}  ({VERIFIED_PATH} / {VERIFIED_SPLIT})")
    print(f"  ood_val  : {len(new_ood_val):>4d}  (subset of ood_test)")
    print(f"\nData directory: {data_dir}/")


if __name__ == "__main__":
    main()
