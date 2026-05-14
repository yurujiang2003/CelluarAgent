#!/usr/bin/env python3
"""Prepare AlpacaEval 1.0 + 2.0 test splits locally.

Pulls the ``tatsu-lab/alpaca_eval`` Hugging Face data files (805
prompts) for BOTH variants:

- ``alpaca_eval.json``                — text-davinci-003 references
                                        (AlpacaEval 1.0 baseline).
- ``alpaca_eval_gpt4_baseline.json`` — gpt-4-1106-preview references
                                        (AlpacaEval 2.0 baseline).

Both files share the SAME 805 instructions; only the ``output`` field
(the reference response) differs. So the seeded shuffle uses the
SAME index permutation for both files, guaranteeing that
``alpaca_eval_test.jsonl`` and ``alpaca_eval_2_test.jsonl`` cover the
SAME 100 instructions — just with different references. This is the
correct way to compare 1.0 and 2.0 OOD numbers head-to-head.

Default split (per the user's spec for the OOD eval scripts):

    test : 100 samples  (seed=12345)

Plus, for compatibility with the five baseline runners (which expect
train / val / test files via the ``BenchmarkAdapter`` plumbing), we
also write small ``train`` (200) and ``val`` (50) partitions.

Usage (from agent-evolve/):

    python environment/tasks/alpaca_eval/scripts/prepare_alpaca_eval_dataset.py
    # or override sizes:
    python environment/tasks/alpaca_eval/scripts/prepare_alpaca_eval_dataset.py \
        --test-size 100 --seed 12345

The script downloads via plain HTTPS (the upstream repo ships its data
as static JSON files in the HF dataset repo, NOT as a parquet config),
so no ``datasets`` SDK / ``HF_TOKEN`` is required.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = MODULE_DIR / "dataset"

# We mirror the official HF resolve URLs. Both files live at the
# repo root; resolve/main returns the raw JSON.
_HF_REPO_BASE = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main"
_VARIANT_SPECS = {
    # variant_id           upstream filename                 reference generator slug
    "alpaca_eval":        ("alpaca_eval.json",                "text_davinci_003"),
    "alpaca_eval_2":      ("alpaca_eval_gpt4_baseline.json",  "gpt4_1106_preview"),
}

logger = logging.getLogger("prepare_alpaca_eval")


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` (atomic via a temp file rename).

    We deliberately do not depend on ``requests`` here so the script
    runs out of the box on a fresh agent-evolve checkout.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    logger.info("Downloading %s → %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "agent-evolve-prepare/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as f:
        while True:
            chunk = resp.read(1 << 15)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def _ensure_local_upstream(variant: str, *, force: bool) -> Path:
    upstream_name, _ = _VARIANT_SPECS[variant]
    cached = DEFAULT_DATA_DIR / f"{variant}_upstream.json"
    if force or not cached.exists():
        url = f"{_HF_REPO_BASE}/{upstream_name}"
        _download(url, cached)
    return cached


def _load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit(f"Unexpected schema in {path}: top level is {type(data).__name__}, want list.")
    return data


def _validate_row(row: dict[str, Any]) -> bool:
    """Reject rows missing the fields env.py / judge.py require."""
    if not row.get("instruction"):
        return False
    if not row.get("output"):  # the reference response
        return False
    return True


def _row_id(row: dict[str, Any], idx: int) -> str:
    """Stable instruction-anchored id.

    Both variants share the SAME 805 instructions in the SAME order
    (see ``tatsu-lab/alpaca_eval`` README), so we anchor the id on
    the row index — this guarantees that ``alpaca_eval`` and
    ``alpaca_eval_2`` files use **identical** ids for the same
    instruction, which is what the cross-variant comparison expects.
    """
    return f"alpaca_eval_{idx:04d}"


def _normalize_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
    """Convert the upstream row to our internal canonical schema."""
    return {
        "id": _row_id(row, idx),
        "instruction": str(row.get("instruction", "")),
        "reference_output": str(row.get("output", "")),
        "reference_generator": str(row.get("generator", "")),
        "source_dataset": str(row.get("dataset", "")),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _slice_indices(total: int, *, train_size: int, val_size: int, test_size: int, seed: int) -> dict[str, list[int]]:
    """Seeded shuffle of [0..total) → disjoint test/val/train slices.

    test takes the FIRST ``test_size`` indices (so test stays anchored
    to the leading slice regardless of train/val sizes; matches the
    user's spec).
    """
    if total < train_size + val_size + test_size:
        raise SystemExit(
            f"Need {train_size + val_size + test_size} rows but only {total} available."
        )
    rng = random.Random(seed)
    order = list(range(total))
    rng.shuffle(order)
    return {
        "test":  order[:test_size],
        "val":   order[test_size : test_size + val_size],
        "train": order[test_size + val_size : test_size + val_size + train_size],
    }


def prepare(
    *,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    out_dir: Path,
    force_download: bool,
) -> dict[str, Any]:
    if test_size <= 0:
        raise SystemExit("--test-size must be > 0")

    # Pull both upstream files. We MUST process variants in lock-step
    # so ``alpaca_eval_test.jsonl`` and ``alpaca_eval_2_test.jsonl``
    # cover the SAME 100 instructions (just with different references).
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    for variant in _VARIANT_SPECS:
        path = _ensure_local_upstream(variant, force=force_download)
        rows = _load_json(path)
        variant_rows[variant] = rows
        logger.info("Loaded %d rows for variant=%s from %s", len(rows), variant, path)

    # Validate that BOTH files have the same number of rows AND share
    # the same instructions in the same order. The upstream repo
    # documents this property; if it ever drifts, fail loudly so the
    # cross-variant comparison stays meaningful.
    sizes = {v: len(rs) for v, rs in variant_rows.items()}
    if len(set(sizes.values())) != 1:
        raise SystemExit(
            f"Variant sizes diverge: {sizes}. The two AlpacaEval files must "
            "share the same instruction order; refusing to slice mismatched data."
        )
    n = next(iter(sizes.values()))
    for i in range(n):
        instructions_at_i = {v: rs[i].get("instruction") for v, rs in variant_rows.items()}
        if len(set(instructions_at_i.values())) != 1:
            raise SystemExit(
                f"Variant instructions diverge at index {i}: {instructions_at_i}. "
                "The two AlpacaEval files must share the same instruction order."
            )

    # Validate per-variant.
    for variant, rs in variant_rows.items():
        bad = [i for i, r in enumerate(rs) if not _validate_row(r)]
        if bad:
            raise SystemExit(
                f"variant={variant} has {len(bad)} invalid rows (e.g. idx {bad[:3]})."
            )

    indices = _slice_indices(
        n, train_size=train_size, val_size=val_size, test_size=test_size, seed=seed,
    )

    manifest_per_variant: dict[str, Any] = {}
    for variant, rs in variant_rows.items():
        normalized = [_normalize_row(rs[i], idx=i) for i in range(len(rs))]
        train_rows = [normalized[i] for i in indices["train"]]
        val_rows   = [normalized[i] for i in indices["val"]]
        test_rows  = [normalized[i] for i in indices["test"]]

        _write_jsonl(out_dir / f"{variant}_train.jsonl", train_rows)
        _write_jsonl(out_dir / f"{variant}_val.jsonl", val_rows)
        _write_jsonl(out_dir / f"{variant}_test.jsonl", test_rows)
        _write_jsonl(out_dir / f"{variant}_full.jsonl", normalized)

        manifest_per_variant[variant] = {
            "reference_generator": _VARIANT_SPECS[variant][1],
            "upstream_filename": _VARIANT_SPECS[variant][0],
            "sizes": {
                "train": len(train_rows),
                "val": len(val_rows),
                "test": len(test_rows),
                "full": len(normalized),
            },
            "ids": {
                "train": [r["id"] for r in train_rows],
                "val":   [r["id"] for r in val_rows],
                "test":  [r["id"] for r in test_rows],
            },
        }

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": "tatsu-lab/alpaca_eval",
            "hf_repo_base": _HF_REPO_BASE,
            "size": n,
        },
        "split": {
            # ``test_first_disjoint_paired`` — same scheme as IFEval
            # (test takes leading slice) but with the extra invariant
            # that BOTH variants use the SAME index permutation.
            "scheme": "test_first_disjoint_paired",
            "seed": seed,
            "train_size": train_size,
            "val_size": val_size,
            "test_size": test_size,
        },
        "variants": manifest_per_variant,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ap = argparse.ArgumentParser(description=__doc__)
    # Defaults match the OOD eval spec: 100 prompts at seed 12345.
    ap.add_argument("--test-size", type=int, default=100)
    ap.add_argument("--val-size", type=int, default=50)
    ap.add_argument("--train-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Output dir (default: {DEFAULT_DATA_DIR}).",
    )
    ap.add_argument(
        "--force-download",
        action="store_true",
        help="Refetch from HuggingFace even if a local <variant>_upstream.json exists.",
    )
    args = ap.parse_args()

    manifest = prepare(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        out_dir=args.out_dir,
        force_download=args.force_download,
    )
    logger.info(
        "Done. test=%d val=%d train=%d (seed=%d) — variants: %s → %s",
        manifest["split"]["test_size"],
        manifest["split"]["val_size"],
        manifest["split"]["train_size"],
        manifest["split"]["seed"],
        ", ".join(manifest["variants"].keys()),
        args.out_dir,
    )


if __name__ == "__main__":
    main()
