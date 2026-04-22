#!/usr/bin/env python3
"""Scan an evaluation experiment's logs and collect episodes that failed
due to infrastructure errors (timeouts, crashes, worker exceptions) —
NOT episodes that merely scored 0.1 (patch didn't pass harness).

Writes ``retry_instances.jsonl`` into the dataset directory so that
``run_swebench_eval_retry.sh`` can re-evaluate just those instances.

Usage (from agent-evolve/):
    python environment/tasks/swebench/scripts/collect_failed_episodes.py \\
        --experiment eval_20260413_163807

    # Custom output path:
    python environment/tasks/swebench/scripts/collect_failed_episodes.py \\
        --experiment eval_20260415_164211 \\
        --output environment/tasks/swebench/data/retry_instances.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SWEBENCH_TASK_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SWEBENCH_TASK_DIR.parent.parent.parent  # agent-evolve
MONITOR_DIR = PROJECT_ROOT / "monitor" / "raw_logs"
DEFAULT_DATA_DIR = SWEBENCH_TASK_DIR / "data"

INFRA_FAIL_MARKERS = [
    "FAILED:",
    "Worker crashed:",
    "Request timed out",
    "timed out",
    "Connection error",
    "RemoteDisconnected",
    "SSLError",
    "ConnectionReset",
    "APIConnectionError",
    "APITimeoutError",
    "ServiceUnavailable",
]


def _is_infra_failure(episode: dict) -> bool:
    """Return True if this episode failed due to infrastructure, not logic."""
    status = episode.get("status_line") or ""
    final = episode.get("final_response") or ""
    combined = f"{status} {final}"

    if any(marker.lower() in combined.lower() for marker in INFRA_FAIL_MARKERS):
        return True

    if episode.get("_error"):
        return True

    if episode.get("tool_calls", episode.get("num_tool_calls", 1)) == 0:
        score = episode.get("outcome", episode.get("score", -1))
        if isinstance(score, dict):
            score = score.get("score", -1)
        if score == 0.0:
            return True

    return False


def _load_eval_summary(experiment_dir: Path) -> list[dict] | None:
    summary_path = experiment_dir / "eval_summary.json"
    if not summary_path.exists():
        return None
    data = json.loads(summary_path.read_text())
    return data.get("per_episode", [])


def _load_episode_files(experiment_dir: Path) -> list[dict]:
    ep_dir = experiment_dir / "episodes"
    if not ep_dir.exists():
        return []
    episodes = []
    for f in sorted(ep_dir.glob("episode_*.json")):
        try:
            ep = json.loads(f.read_text())
            episodes.append(ep)
        except Exception:
            continue
    return episodes


def _extract_episode_id(ep: dict) -> int | None:
    eid = ep.get("episode_id") or ep.get("ep")
    if isinstance(eid, int):
        return eid
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect infrastructure-failed episodes from an eval run for retry.",
    )
    parser.add_argument(
        "--experiment", required=True,
        help="Experiment name (directory under monitor/raw_logs/).",
    )
    parser.add_argument(
        "--dataset-file", default=None,
        help="Path to the original JSONL used in the eval (default: auto-detect from env).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSONL path. Default: <data dir>/retry_instances.jsonl",
    )
    parser.add_argument(
        "--include-low-score", action="store_true",
        help="Also include 0.0 scores even if they don't look like infra failures.",
    )
    args = parser.parse_args()

    experiment_dir = MONITOR_DIR / args.experiment
    if not experiment_dir.exists():
        print(f"ERROR: experiment directory not found: {experiment_dir}", file=sys.stderr)
        sys.exit(1)

    # Load episode results
    episodes = _load_eval_summary(experiment_dir)
    source = "eval_summary.json"
    if episodes is None:
        episodes = _load_episode_files(experiment_dir)
        source = "episode files"
    if not episodes:
        print(f"ERROR: no episode data found in {experiment_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(episodes)} episodes from {source}")

    # Identify failed episodes
    failed_eps: list[int] = []
    for ep in episodes:
        eid = _extract_episode_id(ep)
        if eid is None:
            continue
        if _is_infra_failure(ep):
            failed_eps.append(eid)
        elif args.include_low_score:
            score = ep.get("outcome", ep.get("score", -1))
            if isinstance(score, dict):
                score = score.get("score", -1)
            if score == 0.0:
                failed_eps.append(eid)

    failed_eps.sort()

    if not failed_eps:
        print("No infrastructure failures detected. Nothing to retry.")
        return

    print(f"Found {len(failed_eps)} failed episodes: {failed_eps}")

    # Load original dataset to map episode indices to instances
    dataset_file = args.dataset_file
    if dataset_file is None:
        import os
        local_dir = os.environ.get("SWEBENCH_LOCAL_DATASET", str(DEFAULT_DATA_DIR))
        ds_filename = os.environ.get("SWEBENCH_DATASET_FILE", "test_instances.jsonl")
        dataset_file = str(Path(local_dir) / ds_filename)

    dataset_path = Path(dataset_file)
    if not dataset_path.exists():
        print(f"ERROR: dataset file not found: {dataset_path}", file=sys.stderr)
        print("  Specify --dataset-file explicitly.", file=sys.stderr)
        sys.exit(1)

    all_instances: list[dict] = []
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if line:
                all_instances.append(json.loads(line))

    print(f"Loaded {len(all_instances)} instances from {dataset_path}")

    # Map episode numbers (1-indexed) to instances
    retry_instances: list[dict] = []
    ep_to_instance: dict[int, str] = {}
    for ep_num in failed_eps:
        idx = ep_num - 1
        if 0 <= idx < len(all_instances):
            inst = all_instances[idx]
            retry_instances.append(inst)
            ep_to_instance[ep_num] = inst["instance_id"]
        else:
            print(f"  WARNING: episode {ep_num} out of range (dataset has {len(all_instances)} instances)")

    if not retry_instances:
        print("No matching instances found. Nothing to write.")
        return

    # Write output
    output_path = Path(args.output) if args.output else DEFAULT_DATA_DIR / "retry_instances.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for inst in retry_instances:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(retry_instances)} instances to {output_path}")
    print(f"Instance IDs:")
    for ep_num, iid in sorted(ep_to_instance.items()):
        print(f"  ep {ep_num:>3d} → {iid}")

    print(f"\nTo retry, run:")
    print(f"  bash example/run_swebench_eval_retry.sh")


if __name__ == "__main__":
    main()
