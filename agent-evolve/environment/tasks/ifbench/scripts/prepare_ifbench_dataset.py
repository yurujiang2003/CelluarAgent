#!/usr/bin/env python3
"""Prepare an IFBench train/val/test split locally.

Pulls the ``allenai/IFBench_test`` HuggingFace dataset (300 OOD prompts
with verifiable constraints), seeds a single shuffle, then slices three
disjoint partitions following the same convention used by the rest of
agent-evolve:

    train: 100 samples  (DE / Reflexion / TextGrad / GEPA train pool)
    val  :  50 samples  (selection / probation set during training and
                         checkpoint eval — the "verify" pool)
    test : 100 samples  (held-out final score for the chosen
                         best-on-val checkpoint)

The ``ifbench_upstream.jsonl`` file is vendored under ``dataset/`` (it
ships with the repo so the prep script and verifier tests can run
fully offline). This script re-uses that local copy when present and
only hits HuggingFace when the file is missing or ``--force-download``
is set.

In addition to writing the JSONL splits, the script warms up the NLTK
data cache used by the verifier (``punkt``, ``punkt_tab``,
``stopwords``, ``averaged_perceptron_tagger_eng``) so subprocess
workers spawned by the BenchmarkAdapter can run with
``IFBENCH_OFFLINE=1`` and never touch the network.

Usage (from agent-evolve/):

    python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py
    # or with custom sizes:
    python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py \
        --train-size 100 --val-size 50 --test-size 100 --seed 12345

If huggingface.co is unreachable from the host (common in PRC
environments) AND ``ifbench_upstream.jsonl`` is missing, route the
download through the official mirror:

    HF_ENDPOINT=https://hf-mirror.com \
        python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py

``HF_ENDPOINT`` is honored natively by ``huggingface_hub`` and
``datasets`` — both ``load_dataset`` and ``HfApi`` route through the
mirror automatically. The script does NOT touch the network when the
vendored upstream copy is already present, so on a fresh ``git clone``
no mirror is needed.

The split convention (seeded shuffle + disjoint slices + manifest with
ID lists) intentionally matches Omni-MATH / Terminal-Bench so the four
benchmarks stay comparable downstream.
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
# Vendored copy of upstream ``IFBench_test.jsonl``. We rename it to
# ``ifbench_upstream.jsonl`` so it never shadow-collides with the
# generated ``ifbench_test.jsonl`` split on case-insensitive file
# systems (macOS / Windows default).
LOCAL_UPSTREAM_FILE = DEFAULT_DATA_DIR / "ifbench_upstream.jsonl"

logger = logging.getLogger("prepare_ifbench")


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
    """Pull from HuggingFace and tag rows with their raw position so
    fallback IDs stay anchored to the upstream split even when
    validation drops rows.

    On hosts that cannot reach huggingface.co directly (e.g. PRC
    networks), set ``HF_ENDPOINT=https://hf-mirror.com`` before
    running this script — both ``huggingface_hub`` and ``datasets``
    honor that env var natively. We translate the resulting connection
    error into an actionable message so users don't have to dig
    through the underlying urllib3 stack trace.
    """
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
                "python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py\n"
            )
        else:
            hint += (
                "Check your network / proxy. The vendored "
                "``dataset/ifbench_upstream.jsonl`` lets the script run "
                "fully offline; if you have it from another machine, "
                "drop it into ``environment/tasks/ifbench/dataset/`` and "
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
    """Anchor a stable ID to the source-split position. Upstream
    ``key`` wins; otherwise we fall back to the pre-validation
    ``idx_<n>`` from ``_load_*``."""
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
    """Pre-download NLTK resources to ``ifbench_lib/.nltk_data``.

    Calling this from the prep script means subprocess workers (which
    we typically launch with ``IFBENCH_OFFLINE=1``) inherit a warm
    cache and never have to call out to the NLTK download server.
    """
    sys.path.insert(0, str(MODULE_DIR.parent.parent.parent))
    try:
        from environment.tasks.ifbench.ifbench_lib.instructions_util import (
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
    if min(train_size, val_size, test_size) <= 0:
        raise SystemExit("--train-size / --val-size / --test-size must all be > 0")

    if force_download or not LOCAL_UPSTREAM_FILE.exists():
        rows = _load_hf_rows(dataset, source_split)
        # Re-cache the freshly downloaded upstream copy so subsequent
        # runs can stay offline.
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
    train_rows = [accepted[i] for i in order[:train_size]]
    val_rows = [accepted[i] for i in order[train_size : train_size + val_size]]
    test_rows = [accepted[i] for i in order[train_size + val_size : need]]

    train_ids = [r["id"] for r in train_rows]
    val_ids = [r["id"] for r in val_rows]
    test_ids = [r["id"] for r in test_rows]
    overlap = (set(train_ids) & set(val_ids)) | (set(train_ids) & set(test_ids)) | (set(val_ids) & set(test_ids))
    if overlap:
        raise RuntimeError(f"train/val/test overlap (bug): {sorted(overlap)[:5]}")

    # Strip staging field before persisting.
    for row in train_rows + val_rows + test_rows:
        row.pop("_raw_idx", None)

    _write_jsonl(out_dir / "ifbench_train.jsonl", train_rows)
    _write_jsonl(out_dir / "ifbench_val.jsonl", val_rows)
    _write_jsonl(out_dir / "ifbench_test.jsonl", test_rows)
    # Also write a deduped + validated full pool under ``ifbench_full.jsonl``
    # so callers that pass ``split=full`` see every accepted row in source
    # order. Lower-case + new suffix avoids the macOS case-insensitive
    # collision with the vendored upstream ``IFBench_test.jsonl`` file.
    _write_jsonl(out_dir / "ifbench_full.jsonl", accepted)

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
            "scheme": "seeded_shuffle_disjoint",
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
    ap.add_argument("--train-size", type=int, default=100)
    ap.add_argument("--val-size", type=int, default=50)
    ap.add_argument("--test-size", type=int, default=100)
    # Seed 12345 matches the SWE-Bench rebalanced val pools
    # (val_small15 / val_test35 use the same seed) so the
    # cross-benchmark sampling discipline is identical.
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--dataset", default="allenai/IFBench_test")
    ap.add_argument(
        "--source-split",
        default="train",
        help="HF split to slice from (IFBench_test ships only 'train').",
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
        help="Refetch from HuggingFace even if a local IFBench_test.jsonl exists.",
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
