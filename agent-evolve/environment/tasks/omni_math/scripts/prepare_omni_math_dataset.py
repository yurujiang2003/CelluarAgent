#!/usr/bin/env python3
"""Prepare an Omni-MATH train/test split locally.

Pulls the ``KbsdJames/Omni-MATH`` HuggingFace ``test`` split (4428 olympiad
problems), does a single seeded shuffle, then slices the first ``train-size``
rows as the train split and the next ``test-size`` rows as the disjoint
test split. Writes ``omni_math_{train,test}.jsonl`` plus a ``manifest.json``
under the package's ``dataset/`` directory (which ``env.py`` picks up
automatically via ``_load_local_dataset``).

Usage (from project root):
    python agent-evolve/environment/tasks/omni_math/scripts/prepare_omni_math_dataset.py

    # Non-defaults (all optional):
    python ...prepare_omni_math_dataset.py \
        --train-size 200 --test-size 50 --seed 42 \
        --dataset KbsdJames/Omni-MATH --source-split test

After running, switch between splits via ``OMNI_MATH_SPLIT=train|test``.

The split convention (seeded shuffle + disjoint slice + manifest with ID lists)
matches ``terminal_bench/scripts/prepare_tb_dataset.py`` so the two benchmarks
stay comparable.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = MODULE_DIR / "dataset"

logger = logging.getLogger("prepare_omni_math")


def _load_hf_rows(dataset: str, split: str) -> list[dict[str, Any]]:
    """Pull the requested HuggingFace split. Tag each row with its raw source
    position under ``_raw_idx`` *before* any validation, so fallback IDs stay
    anchored to the upstream split even when validation rules drop rows."""
    from datasets import load_dataset  # lazy so --help works without the dep

    logger.info("Loading %s split=%s from HuggingFace…", dataset, split)
    ds = load_dataset(dataset, split=split)
    rows: list[dict[str, Any]] = []
    for raw_idx, r in enumerate(ds):
        row = dict(r)
        row["_raw_idx"] = raw_idx
        rows.append(row)
    logger.info("Fetched %d rows", len(rows))
    return rows


def _row_id(row: dict[str, Any]) -> str:
    """Pick a stable ID anchored to the *source split* position. Upstream IDs
    (``id`` / ``problem_id`` / …) win; otherwise the pre-validation raw
    position ``idx_N`` falls out of ``_load_hf_rows``."""
    for key in ("id", "problem_id", "source_id", "uuid"):
        val = row.get(key)
        if val not in (None, ""):
            return str(val)
    return f"idx_{row['_raw_idx']}"


def _hf_commit_sha(dataset: str) -> str | None:
    """Best-effort fetch of the HF dataset repo's current commit SHA. Lets the
    manifest survive upstream mutations of the test split."""
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(dataset).sha
    except Exception as exc:  # pragma: no cover — metadata is advisory
        logger.warning("Could not fetch HF commit SHA for %s: %s", dataset, exc)
        return None


def _validate_row(row: dict[str, Any]) -> bool:
    """Reject rows missing the fields env.py's _format_sample requires."""
    problem = row.get("problem") or row.get("question") or row.get("prompt")
    answer = row.get("answer") or row.get("target") or row.get("final_answer")
    return bool(problem) and answer not in (None, "")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(
    *,
    train_size: int,
    test_size: int,
    seed: int,
    dataset: str,
    source_split: str,
    out_dir: Path,
) -> dict[str, Any]:
    if train_size <= 0 or test_size <= 0:
        raise SystemExit("--train-size and --test-size must both be > 0")

    rows = _load_hf_rows(dataset, source_split)
    accepted = [r for r in rows if _validate_row(r)]
    dropped = len(rows) - len(accepted)
    if dropped:
        logger.warning("Dropped %d rows missing problem/answer fields", dropped)

    need = train_size + test_size
    if len(accepted) < need:
        raise SystemExit(
            f"Only {len(accepted)} valid rows in {dataset}:{source_split}; "
            f"need {need} = train={train_size} + test={test_size}."
        )

    # Stable IDs anchored to the source split. `_row_id` reads `_raw_idx`
    # assigned by `_load_hf_rows` before validation, so dropping invalid rows
    # does not shift surviving IDs.
    for row in accepted:
        row["id"] = _row_id(row)

    rng = random.Random(seed)
    order = list(range(len(accepted)))
    rng.shuffle(order)
    train_rows = [accepted[i] for i in order[:train_size]]
    test_rows = [accepted[i] for i in order[train_size:train_size + test_size]]

    train_ids = [r["id"] for r in train_rows]
    test_ids = [r["id"] for r in test_rows]
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise RuntimeError(f"train/test overlap (bug): {sorted(overlap)[:5]}")

    # Strip the internal `_raw_idx` before persisting — it was a staging field,
    # not part of the sample payload env.py should see at runtime.
    for row in train_rows + test_rows:
        row.pop("_raw_idx", None)

    _write_jsonl(out_dir / "omni_math_train.jsonl", train_rows)
    _write_jsonl(out_dir / "omni_math_test.jsonl", test_rows)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": dataset,
            "split": source_split,
            "size": len(rows),
            "hf_commit_sha": _hf_commit_sha(dataset),
        },
        "accepted_after_validation": len(accepted),
        "dropped": dropped,
        "split": {
            "scheme": "seeded_shuffle_disjoint",
            "seed": seed,
            "train_size": len(train_rows),
            "test_size": len(test_rows),
            "train_ids": train_ids,
            "test_ids": test_ids,
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-size", type=int, default=200)
    ap.add_argument("--test-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default="KbsdJames/Omni-MATH")
    ap.add_argument("--source-split", default="test",
                    help="HF split to slice from (Omni-MATH only ships 'test').")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help=f"Output dir (default: {DEFAULT_DATA_DIR}).")
    args = ap.parse_args()

    manifest = prepare(
        train_size=args.train_size,
        test_size=args.test_size,
        seed=args.seed,
        dataset=args.dataset,
        source_split=args.source_split,
        out_dir=args.out_dir,
    )
    logger.info(
        "Done. train=%d test=%d (seed=%d) → %s",
        manifest["split"]["train_size"],
        manifest["split"]["test_size"],
        manifest["split"]["seed"],
        args.out_dir,
    )


if __name__ == "__main__":
    main()
