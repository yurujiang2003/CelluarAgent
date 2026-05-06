#!/usr/bin/env python3
"""Prepare the IFEval test split locally.

Pulls the ``google/IFEval`` HuggingFace dataset (541 OOD-style
instruction-following prompts with verifiable constraints), seeds a
single shuffle, then slices a held-out test partition for our OOD
evaluation runs.

Default split (per the user's spec for the OOD eval scripts):

    test : 100 samples  (seed=12345)

The full upstream pool (541 prompts) is also persisted under
``ifeval_full.jsonl`` so callers that want to cross-check against the
official IFEval leaderboard can pass ``EVAL_DATASET_FILE=ifeval_full.jsonl``
to the eval launcher.

For symmetry with IFBench / Omni-MATH (where the BenchmarkAdapter
expects ``train`` / ``val`` files when invoked from the five baseline
runners) we also write small ``train`` (200) and ``val`` (50) partitions
so ``run_<baseline>_benchmark.py --benchmark ifeval`` works out of the
box. The OOD eval scripts only ever read ``test``.

Usage (from agent-evolve/):

    python environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py
    # or override sizes:
    python environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py \
        --test-size 100 --seed 12345

If huggingface.co is unreachable, route through the official mirror:

    HF_ENDPOINT=https://hf-mirror.com \
        python environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = MODULE_DIR / "dataset"
LOCAL_UPSTREAM_FILE = DEFAULT_DATA_DIR / "ifeval_upstream.jsonl"

logger = logging.getLogger("prepare_ifeval")


def _load_local_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_raw_idx"] = raw_idx
            rows.append(row)
    logger.info("Loaded %d rows from %s", len(rows), path)
    return rows


def _load_hf_rows(dataset: str, split: str) -> list[dict[str, Any]]:
    """Pull from HuggingFace and tag rows with their raw position."""
    from datasets import load_dataset  # lazy so --help works without the dep

    endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co")
    logger.info(
        "Loading %s split=%s from HuggingFace (endpoint=%s)…",
        dataset, split, endpoint,
    )
    try:
        ds = load_dataset(dataset, split=split)
    except Exception as exc:
        is_timeout = "timed out" in str(exc).lower() or "timeout" in str(exc).lower()
        hint = (
            "\n\nFAILED to fetch the dataset from HuggingFace.\n"
            f"Endpoint in use: {endpoint}\n"
        )
        if is_timeout and endpoint == "https://huggingface.co":
            hint += (
                "huggingface.co looks unreachable from this host. Retry via "
                "the official mirror by re-running with:\n\n"
                "    HF_ENDPOINT=https://hf-mirror.com "
                "python environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py\n"
            )
        else:
            hint += (
                "Check your network / proxy. The vendored "
                "``dataset/ifeval_upstream.jsonl`` lets the script run "
                "fully offline; if you have it from another machine, "
                "drop it into ``environment/tasks/ifeval/dataset/`` and "
                "re-run.\n"
            )
        raise SystemExit(hint) from exc
    rows: list[dict[str, Any]] = []
    for raw_idx, r in enumerate(ds):
        row = dict(r)
        row["_raw_idx"] = raw_idx
        rows.append(row)
    logger.info("Fetched %d rows", len(rows))
    return rows


def _row_id(row: dict[str, Any]) -> str:
    val = row.get("key")
    if val not in (None, ""):
        return str(val)
    return f"idx_{row['_raw_idx']}"


def _hf_commit_sha(dataset: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(dataset).sha
    except Exception as exc:  # pragma: no cover — metadata is advisory
        logger.warning("Could not fetch HF commit SHA for %s: %s", dataset, exc)
        return None


def _validate_row(row: dict[str, Any]) -> bool:
    """Reject rows missing the fields env.py / verifier require."""
    if not row.get("prompt"):
        return False
    ids = row.get("instruction_id_list")
    kwargs = row.get("kwargs")
    if not isinstance(ids, list) or not isinstance(kwargs, list):
        return False
    if len(ids) != len(kwargs):
        return False
    return True


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _warm_nltk_cache() -> None:
    """Pre-download NLTK resources to ``ifeval_lib/.nltk_data``."""
    sys.path.insert(0, str(MODULE_DIR.parent.parent.parent))
    try:
        from environment.tasks.ifeval.ifeval_lib.instructions_util import (
            download_nltk_resources,
            _NLTK_DATA_DIR,  # type: ignore[attr-defined]
        )
    except Exception as exc:  # pragma: no cover — warm-up is advisory
        logger.warning("Could not import NLTK warm-up helper: %s", exc)
        return

    logger.info("Warming NLTK cache at %s …", _NLTK_DATA_DIR)
    download_nltk_resources()
    logger.info("NLTK cache ready.")


def prepare(
    *,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    dataset: str,
    source_split: str,
    out_dir: Path,
    force_download: bool,
) -> dict[str, Any]:
    if test_size <= 0:
        raise SystemExit("--test-size must be > 0")

    if force_download or not LOCAL_UPSTREAM_FILE.exists():
        rows = _load_hf_rows(dataset, source_split)
        if force_download or not LOCAL_UPSTREAM_FILE.exists():
            _write_jsonl(LOCAL_UPSTREAM_FILE, [
                {k: v for k, v in r.items() if k != "_raw_idx"} for r in rows
            ])
            logger.info("Cached upstream copy at %s", LOCAL_UPSTREAM_FILE)
    else:
        logger.info("Reusing local %s (use --force-download to refresh)", LOCAL_UPSTREAM_FILE)
        rows = _load_local_rows(LOCAL_UPSTREAM_FILE)

    accepted = [r for r in rows if _validate_row(r)]
    dropped = len(rows) - len(accepted)
    if dropped:
        logger.warning("Dropped %d invalid rows", dropped)

    need = train_size + val_size + test_size
    if len(accepted) < need:
        raise SystemExit(
            f"Only {len(accepted)} valid rows in {dataset}:{source_split}; "
            f"need {need} = train={train_size} + val={val_size} + test={test_size}."
        )

    for row in accepted:
        row["id"] = _row_id(row)

    rng = random.Random(seed)
    order = list(range(len(accepted)))
    rng.shuffle(order)
    # ──────────────────────────────────────────────────────────────────
    # Split policy: for OOD evaluation the user's spec pins
    # ``test=100`` with ``seed=12345`` from the upstream HF split. We
    # take the FIRST 100 indices of the seeded shuffle as the test
    # pool so any future re-runs (with the same seed) produce the
    # same 100 prompts — this is the same convention IFBench uses.
    # The remaining indices form train/val partitions in case any
    # baseline runner needs them.
    # ──────────────────────────────────────────────────────────────────
    test_rows = [accepted[i] for i in order[:test_size]]
    val_rows = [accepted[i] for i in order[test_size : test_size + val_size]]
    train_rows = [accepted[i] for i in order[test_size + val_size : need]]

    test_ids = [r["id"] for r in test_rows]
    val_ids = [r["id"] for r in val_rows]
    train_ids = [r["id"] for r in train_rows]
    overlap = (set(train_ids) & set(val_ids)) | (set(train_ids) & set(test_ids)) | (set(val_ids) & set(test_ids))
    if overlap:
        raise RuntimeError(f"train/val/test overlap (bug): {sorted(overlap)[:5]}")

    for row in train_rows + val_rows + test_rows:
        row.pop("_raw_idx", None)

    _write_jsonl(out_dir / "ifeval_train.jsonl", train_rows)
    _write_jsonl(out_dir / "ifeval_val.jsonl", val_rows)
    _write_jsonl(out_dir / "ifeval_test.jsonl", test_rows)
    _write_jsonl(out_dir / "ifeval_full.jsonl", accepted)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "dataset": dataset,
            "split": source_split,
            "size": len(rows),
            "hf_commit_sha": _hf_commit_sha(dataset) if force_download else None,
        },
        "accepted_after_validation": len(accepted),
        "dropped": dropped,
        "split": {
            # ``test_first_disjoint`` — explicitly different name from
            # IFBench's ``seeded_shuffle_disjoint`` because IFEval
            # takes the test pool first (so test is anchored to the
            # leading 100 indices regardless of train/val sizes; this
            # matches the user's spec).
            "scheme": "test_first_disjoint",
            "seed": seed,
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "test_size": len(test_rows),
            "train_ids": train_ids,
            "val_ids": val_ids,
            "test_ids": test_ids,
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _warm_nltk_cache()
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ap = argparse.ArgumentParser(description=__doc__)
    # Defaults match the OOD eval spec: 100 prompts at seed 12345.
    ap.add_argument("--test-size", type=int, default=100)
    ap.add_argument("--val-size", type=int, default=50)
    ap.add_argument("--train-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--dataset", default="google/IFEval")
    ap.add_argument(
        "--source-split",
        default="train",
        # IFEval ships the prompts as a single ``train`` split on HF
        # (the ``train`` label here is just HF's default; semantically
        # they are the held-out IFEval evaluation prompts).
        help="HF split to slice from (google/IFEval ships only 'train').",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Output dir (default: {DEFAULT_DATA_DIR}).",
    )
    ap.add_argument(
        "--force-download",
        action="store_true",
        help="Refetch from HuggingFace even if a local ifeval_upstream.jsonl exists.",
    )
    args = ap.parse_args()

    manifest = prepare(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        dataset=args.dataset,
        source_split=args.source_split,
        out_dir=args.out_dir,
        force_download=args.force_download,
    )
    logger.info(
        "Done. train=%d val=%d test=%d (seed=%d) → %s",
        manifest["split"]["train_size"],
        manifest["split"]["val_size"],
        manifest["split"]["test_size"],
        manifest["split"]["seed"],
        args.out_dir,
    )


if __name__ == "__main__":
    main()
