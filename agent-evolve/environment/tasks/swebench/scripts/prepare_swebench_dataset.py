#!/usr/bin/env python3
"""Download SWE-Bench datasets from HuggingFace, sample train / test splits,
and persist them locally as JSONL + manifest so runs can avoid HuggingFace.

When train and test use the same (subset, split), sampling is disjoint: one
shuffle splits the pool so instance IDs never overlap.

Usage (from repo root):
    python agent-evolve/environment/tasks/swebench/scripts/prepare_swebench_dataset.py \\
        --train-subset lite --train-sample-size 100 \\
        --test-subset lite --test-sample-size 100

From agent-evolve/:
    python environment/tasks/swebench/scripts/prepare_swebench_dataset.py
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

SCRIPT_DIR = Path(__file__).resolve().parent
SWEBENCH_TASK_DIR = SCRIPT_DIR.parent

def _normalize_proxy_env_for_httpx() -> None:
    """Ensure proxy URLs work with ``httpx`` (used by ``huggingface_hub``).

    - Bare ``host:port`` → ``http://host:port``.
    - ``socks://...`` → ``socks5h://...`` — ``httpx`` does not accept the generic
      ``socks://`` scheme (only ``socks5`` / ``socks5h``). Clash and some tools
      emit ``socks://127.0.0.1:7890``; map it to ``socks5h`` (DNS via proxy).
      Requires ``pip install httpx[socks]`` / ``socksio`` for SOCKS to work.
    """
    keys = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    )
    for key in keys:
        raw = os.environ.get(key)
        if not raw:
            continue
        val = raw.strip()
        if not val or val.lower() in ("no", "none", "false", "off", "disable", "direct"):
            continue
        # Generic SOCKS URL — httpx only knows socks5 / socks5h, not "socks"
        if val.lower().startswith("socks://"):
            host_port = val.split("://", 1)[1].rstrip("/")
            os.environ[key] = f"socks5h://{host_port}"
            continue
        if "://" in val:
            continue
        # [IPv6]:port
        if val.startswith("[") and "]:" in val:
            os.environ[key] = f"http://{val}"
            continue
        # host:port or IPv4:port (single colon)
        if val.count(":") == 1 and re.match(r"^[^/\s]+:\d+$", val):
            os.environ[key] = f"http://{val}"


def _require_socksio_if_socks_proxy() -> None:
    """``httpx`` needs ``socksio`` when any proxy URL uses SOCKS; fail fast with a hint."""
    uses_socks = False
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        val = os.environ.get(key, "").strip().lower()
        if not val:
            continue
        if "socks5" in val or "socks4" in val or val.startswith("socks"):
            uses_socks = True
            break
    if not uses_socks:
        return
    try:
        import socksio  # noqa: F401
    except ImportError:
        print(
            "ERROR: A SOCKS proxy is set in the environment, but 'socksio' is not installed.\n"
            "huggingface_hub uses httpx, which requires socksio for SOCKS.\n\n"
            "  pip install socksio\n\n"
            "Or switch to an HTTP proxy (many Clash setups use port 7890 for HTTP), e.g.:\n"
            "  export https_proxy=http://127.0.0.1:7890\n"
            "  unset ALL_PROXY",
            file=sys.stderr,
        )
        sys.exit(1)


DATASET_MAPPING: dict[str, str] = {
    "full": "princeton-nlp/SWE-Bench",
    "verified": "princeton-nlp/SWE-Bench_Verified",
    "lite": "princeton-nlp/SWE-Bench_Lite",
    "multimodal": "princeton-nlp/SWE-Bench_Multimodal",
    "multilingual": "swe-bench/SWE-Bench_Multilingual",
    "smith": "SWE-bench/SWE-smith",
    "_test": "klieret/swe-bench-dummy-test-dataset",
    "rebench": "nebius/SWE-rebench",
}


def _load_pool(subset: str, split: str) -> tuple[str, list[dict]]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    dataset_path = DATASET_MAPPING.get(subset, subset)
    ds = load_dataset(dataset_path, split=split)
    return dataset_path, list(ds)


def _sample_disjoint(
    pool: list[dict],
    train_n: int,
    test_n: int,
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    """Split *pool* into train/test with no overlap. Order follows one shuffle."""
    total = len(pool)
    if train_n < 0 or test_n < 0:
        print("ERROR: train/test sample sizes must be non-negative.", file=sys.stderr)
        sys.exit(1)
    if train_n + test_n > total:
        print(
            f"ERROR: train_sample_size ({train_n}) + test_sample_size ({test_n}) = {train_n + test_n} "
            f"exceeds pool size ({total}). Disjoint sampling impossible.",
            file=sys.stderr,
        )
        sys.exit(1)
    order = list(range(total))
    rng.shuffle(order)
    train_indices = order[:train_n]
    test_indices = order[train_n : train_n + test_n]
    train_instances = [pool[i] for i in train_indices]
    test_instances = [pool[i] for i in test_indices]
    return train_instances, test_instances


def _sample_independent(
    pool: list[dict],
    n: int,
    rng: random.Random,
) -> list[dict]:
    total = len(pool)
    if n < 0:
        print("ERROR: sample size must be non-negative.", file=sys.stderr)
        sys.exit(1)
    if n == 0:
        return []
    if n > total:
        print(
            f"ERROR: sample size ({n}) exceeds pool size ({total}).",
            file=sys.stderr,
        )
        sys.exit(1)
    return rng.sample(pool, n)


def main() -> None:
    _normalize_proxy_env_for_httpx()
    _require_socksio_if_socks_proxy()

    parser = argparse.ArgumentParser(
        description="Download and sample SWE-Bench train/test datasets for local offline use.",
    )
    # Train
    parser.add_argument(
        "--train-subset", default="lite",
        help=f"Train subset ({', '.join(DATASET_MAPPING)}). Default: lite",
    )
    parser.add_argument("--train-split", default="test", help="Train split. Default: test")
    parser.add_argument(
        "--train-sample-size", type=int, default=100,
        help="Train instances to sample. Default: 100. Use 0 for empty train set.",
    )
    # Test
    parser.add_argument(
        "--test-subset", default="lite",
        help=f"Test subset. Default: lite (same as train by default).",
    )
    parser.add_argument("--test-split", default="test", help="Test split. Default: test")
    parser.add_argument(
        "--test-sample-size", type=int, default=100,
        help="Test instances to sample. Default: 100. Use 0 for empty test set.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed. Default: 42")
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory. Default: <swebench task>/data/",
    )
    # Backward compatibility (single-file era)
    parser.add_argument(
        "--subset", default=None,
        help="(Deprecated) Sets --train-subset and --test-subset if given.",
    )
    parser.add_argument(
        "--split", default=None,
        help="(Deprecated) Sets --train-split and --test-split if given.",
    )
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="(Deprecated) Sets --train-sample-size only.",
    )
    args = parser.parse_args()

    if args.subset is not None:
        args.train_subset = args.subset
        args.test_subset = args.subset
    if args.split is not None:
        args.train_split = args.split
        args.test_split = args.split
    if args.sample_size is not None:
        args.train_sample_size = args.sample_size

    output_dir = Path(args.output) if args.output else SWEBENCH_TASK_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError:
        print("ERROR: 'datasets' package not installed. Run: pip install datasets", file=sys.stderr)
        sys.exit(1)

    train_key = (args.train_subset, args.train_split)
    test_key = (args.test_subset, args.test_split)
    same_pool = train_key == test_key

    train_instances: list[dict] = []
    test_instances: list[dict] = []
    train_path_str = ""
    test_path_str = ""
    total_train_pool = 0
    total_test_pool = 0

    if same_pool:
        print(
            f"Train and test share one pool: {args.train_subset}/{args.train_split} "
            f"(disjoint sampling, seed={args.seed})."
        )
        train_path_str, pool = _load_pool(args.train_subset, args.train_split)
        test_path_str = train_path_str
        total_train_pool = total_test_pool = len(pool)
        print(f"  Loaded {total_train_pool} instances from {train_path_str}")

        rng = random.Random(args.seed)
        train_instances, test_instances = _sample_disjoint(
            pool, args.train_sample_size, args.test_sample_size, rng
        )
        overlap = {i["instance_id"] for i in train_instances} & {
            i["instance_id"] for i in test_instances
        }
        if overlap:
            print(f"ERROR: internal bug — overlap: {overlap}", file=sys.stderr)
            sys.exit(1)
    else:
        rng_train = random.Random(args.seed)
        rng_test = random.Random(args.seed + 10_007)

        print(f"Loading train pool: {args.train_subset}/{args.train_split} ...")
        train_path_str, pool_t = _load_pool(args.train_subset, args.train_split)
        total_train_pool = len(pool_t)
        print(f"  {total_train_pool} instances from {train_path_str}")
        train_instances = _sample_independent(pool_t, args.train_sample_size, rng_train)

        print(f"Loading test pool: {args.test_subset}/{args.test_split} ...")
        test_path_str, pool_e = _load_pool(args.test_subset, args.test_split)
        total_test_pool = len(pool_e)
        print(f"  {total_test_pool} instances from {test_path_str}")
        test_instances = _sample_independent(pool_e, args.test_sample_size, rng_test)

    # Write JSONL
    train_path = output_dir / "train_instances.jsonl"
    with open(train_path, "w") as f:
        for inst in train_instances:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(train_instances)} train instances -> {train_path}")

    test_path = output_dir / "test_instances.jsonl"
    with open(test_path, "w") as f:
        for inst in test_instances:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(test_instances)} test instances  -> {test_path}")

    manifest = {
        "train": {
            "subset": args.train_subset,
            "split": args.train_split,
            "dataset_path": train_path_str,
            "sample_size": len(train_instances),
            "total_available_in_pool": total_train_pool,
            "instance_ids": [i["instance_id"] for i in train_instances],
        },
        "test": {
            "subset": args.test_subset,
            "split": args.test_split,
            "dataset_path": test_path_str,
            "sample_size": len(test_instances),
            "total_available_in_pool": total_test_pool,
            "instance_ids": [i["instance_id"] for i in test_instances],
        },
        "same_pool_disjoint": same_pool,
        "seed": args.seed,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  Wrote manifest -> {manifest_path}")

    print(f"\nDone. Output directory: {output_dir}/")
    tid = manifest["train"]["instance_ids"]
    xid = manifest["test"]["instance_ids"]
    if tid:
        print(f"  Train IDs (first 5): {tid[:5]}")
    if xid:
        print(f"  Test IDs  (first 5): {xid[:5]}")


if __name__ == "__main__":
    main()
