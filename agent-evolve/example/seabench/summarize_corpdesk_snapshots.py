#!/usr/bin/env python3
"""Summarize CorpDesk snapshot results with a fixed validation/test split."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path


TASK_RE = re.compile(r"corpdesk_v1_(\d+)_0")
STEP_RE = re.compile(r"step_(\d+)\.pkl\.gz$")


@dataclass
class EpisodeResult:
    task_id: int
    reward: float
    matched_points: float
    total_points: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--val-start", type=int, default=101)
    parser.add_argument("--val-end", type=int, default=112)
    parser.add_argument("--test-start", type=int, default=113)
    parser.add_argument("--test-end", type=int, default=132)
    return parser.parse_args()


def load_episode(summary_path: Path) -> EpisodeResult | None:
    task_match = TASK_RE.search(str(summary_path))
    if not task_match:
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    steps: list[tuple[int, Path]] = []
    for path in summary_path.parent.glob("step_*.pkl.gz"):
        match = STEP_RE.search(path.name)
        if match:
            steps.append((int(match.group(1)), path))
    matched_points = 0.0
    total_points = 0.0
    if steps:
        with gzip.open(max(steps)[1], "rb") as handle:
            final_step = pickle.load(handle)
        task_info = final_step.task_info or {}
        matched_points = float(task_info.get("matched_points", 0) or 0)
        total_points = float(task_info.get("total_points", 0) or 0)
    return EpisodeResult(
        task_id=int(task_match.group(1)),
        reward=float(summary.get("cum_reward", 0) or 0),
        matched_points=matched_points,
        total_points=total_points,
    )


def collect(eval_root: Path) -> dict[str, list[EpisodeResult]]:
    results: dict[str, list[EpisodeResult]] = {}
    for snapshot_dir in sorted(path for path in eval_root.iterdir() if path.is_dir()):
        episodes = [
            episode
            for path in snapshot_dir.rglob("summary_info.json")
            if (episode := load_episode(path)) is not None
        ]
        if episodes:
            results[snapshot_dir.name] = episodes
    if not results:
        raise SystemExit(f"No snapshot results found under {eval_root}")
    return results


def summarize_split(
    episodes: list[EpisodeResult],
    task_ids: range,
    expected_points: dict[int, float],
) -> dict[str, float | int]:
    by_task = {episode.task_id: episode for episode in episodes}
    selected = [by_task[task_id] for task_id in task_ids if task_id in by_task]
    denominator = sum(expected_points.get(task_id, 0) for task_id in task_ids)
    matched = sum(episode.matched_points for episode in selected)
    return {
        "tasks": len(selected),
        "successes": sum(episode.reward > 0 for episode in selected),
        "success_rate": sum(episode.reward > 0 for episode in selected) / len(selected) if selected else 0.0,
        "matched_points": matched,
        "total_points": denominator,
        "partial_rate": matched / denominator if denominator else 0.0,
        "any_progress": sum(episode.matched_points > 0 for episode in selected),
        "any_progress_rate": sum(episode.matched_points > 0 for episode in selected) / len(selected) if selected else 0.0,
    }


def main() -> int:
    args = parse_args()
    eval_root = args.eval_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else eval_root
    output_dir.mkdir(parents=True, exist_ok=True)
    results = collect(eval_root)
    expected_points: dict[int, float] = {}
    for episodes in results.values():
        for episode in episodes:
            expected_points[episode.task_id] = max(
                expected_points.get(episode.task_id, 0),
                episode.total_points,
            )

    val_ids = range(args.val_start, args.val_end + 1)
    test_ids = range(args.test_start, args.test_end + 1)
    rows: list[dict[str, object]] = []
    details: dict[str, dict[str, object]] = {}
    for snapshot, episodes in sorted(results.items()):
        val = summarize_split(episodes, val_ids, expected_points)
        test = summarize_split(episodes, test_ids, expected_points)
        details[snapshot] = {"validation": val, "test": test}
        rows.append(
            {
                "snapshot": snapshot,
                "val_tasks": val["tasks"],
                "val_successes": val["successes"],
                "val_success_rate": val["success_rate"],
                "val_partial_rate": val["partial_rate"],
                "val_any_progress_rate": val["any_progress_rate"],
                "test_tasks": test["tasks"],
                "test_successes": test["successes"],
                "test_success_rate": test["success_rate"],
                "test_partial_rate": test["partial_rate"],
                "test_any_progress_rate": test["any_progress_rate"],
            }
        )

    complete_rows = [row for row in rows if row["val_tasks"] == len(val_ids) and row["test_tasks"] == len(test_ids)]
    if not complete_rows:
        raise SystemExit("No snapshot has a complete validation and test result set.")
    selected = max(
        complete_rows,
        key=lambda row: (
            float(row["val_success_rate"]),
            float(row["val_partial_rate"]),
            float(row["val_any_progress_rate"]),
            str(row["snapshot"]),
        ),
    )

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    selection = {
        "selection_rule": "max validation binary, then validation partial, then validation any-progress",
        "validation_task_ids": list(val_ids),
        "test_task_ids": list(test_ids),
        "selected_snapshot": selected["snapshot"],
        "selected_metrics": details[str(selected["snapshot"])],
        "expected_points_by_task": expected_points,
    }
    (output_dir / "selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(selection, indent=2, ensure_ascii=False))
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
