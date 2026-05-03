#!/usr/bin/env python3
"""Evaluate every learned-skill snapshot on the CLWebBench split."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_root", type=Path, help="Directory containing skill snapshot subdirectories.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for per-snapshot eval logs.")
    parser.add_argument("--snapshot-glob", default="*", help="Glob for selecting snapshot directories.")
    parser.add_argument("--env", default=os.getenv("CLWEBBENCH_ENV", "corpdesk"), choices=["corpdesk", "shopping"])
    parser.add_argument("--split", default=os.getenv("CLWEBBENCH_SPLIT", "test"), choices=["train", "test", "all"])
    parser.add_argument("--task-id", action="append", default=None, help="Evaluate only this task id; may repeat.")
    parser.add_argument("--episodes", type=int, default=None, help="Limit number of tasks evaluated per snapshot.")
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "1")), help="Number of concurrent tasks per snapshot.")
    parser.add_argument("--max-turns", type=int, default=int(os.getenv("MAX_TURNS", "10")))
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("MAX_TOKENS", "8000")))
    parser.add_argument("--reward-mode", default=os.getenv("CLWEBBENCH_REWARD_MODE", "binary"))
    parser.add_argument("--clwebbench-root", default=os.getenv("CLWEBBENCH_ROOT", ""))
    parser.add_argument("--output-preview-chars", type=int, default=int(os.getenv("OUTPUT_PREVIEW_CHARS", "1000")))
    parser.add_argument("--save-raw-output", action="store_true")
    parser.add_argument("--save-messages", action="store_true")
    return parser.parse_args()


def _snapshot_dirs(root: Path, pattern: str) -> list[Path]:
    snapshots = [path for path in sorted(root.glob(pattern)) if path.is_dir()]
    if not snapshots:
        raise SystemExit(f"No snapshot directories matched: {root / pattern}")
    return snapshots


def _extract_json_object(text: str) -> dict[str, Any]:
    from environment.tasks.clwebbench.direct_eval import extract_json_object

    return extract_json_object(text)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _build_direct_prompt(observation: dict[str, Any]) -> str:
    from environment.tasks.clwebbench.direct_eval import build_direct_prompt

    return build_direct_prompt(observation)


def _build_json_retry_prompt() -> str:
    from environment.tasks.clwebbench.direct_eval import build_json_retry_prompt

    return build_json_retry_prompt()


def _run_direct_eval_task(
    *,
    snapshot: Path,
    task_id: str,
    episode_id: int,
    env_name: str,
    split: str,
    reward_mode: str,
    clwebbench_root: str | None,
    max_turns: int,
    max_tokens: int,
    output_preview_chars: int,
    save_raw_output: bool,
    save_messages: bool,
) -> dict[str, Any]:
    from environment.tasks.clwebbench.direct_eval import run_direct_clwebbench_episode

    start = time.time()
    messages: list[dict[str, Any]] = []
    output_text = ""
    payload: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    step: dict[str, Any] = {}
    error: str | None = None

    try:
        direct = run_direct_clwebbench_episode(
            task_id=task_id,
            env_name=env_name,
            skills_dir=snapshot,
            reward_mode=reward_mode,
            clwebbench_root=clwebbench_root,
            max_tokens=max_tokens,
            max_turns=max_turns,
            save_messages=save_messages,
        )
        output_text = str(direct.get("output_text", "") or "")
        payload = direct.get("submitted_answer")
        observation = direct.get("observation")
        step = direct.get("env_step", {})
        messages = list(direct.get("messages", []) or [])
    except Exception as exc:
        error = str(exc).split("\n")[0][:500]

    score = float(step.get("reward", 0.0) or 0.0)
    correct = bool(step.get("correct", False))
    matched_points = int(step.get("matched_points", 0) or 0)
    total_points = int(step.get("total_points", 0) or 0)
    fractional_score = (matched_points / total_points) if total_points else 0.0
    duration = time.time() - start
    trace_dict: dict[str, Any] = {
        "task": task_id,
        "skills_loaded": [],
        "tool_calls_log": [],
        "final_response": output_text,
        "direct_eval": True,
        "submitted_answer": payload,
    }
    if save_messages:
        trace_dict["messages"] = messages
        trace_dict["observation"] = observation

    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "score": score,
        "fractional_score": fractional_score,
        "matched_points": matched_points,
        "total_points": total_points,
        "correct": correct,
        "duration_sec": round(duration, 3),
        "details": step.get("details", ""),
        "error": error,
        "raw_output_preview": output_text[:output_preview_chars],
        "raw_output": output_text if save_raw_output else None,
        "env_step": step,
        "trace_dict": trace_dict,
    }


def main() -> None:
    args = _parse_args()
    snapshot_root = args.snapshot_root.expanduser().resolve()
    if not snapshot_root.exists():
        raise SystemExit(f"Snapshot root not found: {snapshot_root}")

    from environment.tasks.clwebbench.env import list_clwebbench_task_ids
    from monitor.collector import ExperimentRecorder

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = PROJECT_ROOT / "monitor" / "raw_logs" / f"clwebbench_snapshot_eval_{time.strftime('%Y%m%d_%H%M%S')}"
    elif not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    snapshots = _snapshot_dirs(snapshot_root, args.snapshot_glob)
    if args.task_id:
        task_ids = list(dict.fromkeys(args.task_id))
    else:
        task_ids = list_clwebbench_task_ids(
            env=args.env,
            split=args.split,
            clwebbench_root=args.clwebbench_root or None,
        )
    if args.episodes is not None:
        task_ids = task_ids[: args.episodes]
    if not task_ids:
        raise SystemExit(f"No CLWebBench tasks found for env={args.env!r}, split={args.split!r}")

    print("══════════════════════════════════════════════════════════")
    print("  CLWebBench snapshot evaluation")
    print(f"  Snapshot root : {snapshot_root}")
    print(f"  Matched dirs  : {len(snapshots)}")
    print(f"  Output dir    : {output_dir}")
    print(f"  Env / split   : {args.env} / {args.split}")
    print(f"  Test tasks    : {len(task_ids)}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Max turns     : {args.max_turns}")
    print(f"  Max tokens    : {args.max_tokens}")
    print(f"  Output preview: {args.output_preview_chars} chars")
    print(f"  Reward mode   : {args.reward_mode}")
    print(f"  LLM provider  : {os.getenv('LLM_PROVIDER', 'openai')}")
    if os.getenv("MODEL_ID"):
        print(f"  Model ID      : {os.getenv('MODEL_ID')}")
    print("══════════════════════════════════════════════════════════")
    print("")

    _write_json(
        output_dir / "task_ids.json",
        {
            "env": args.env,
            "split": args.split,
            "count": len(task_ids),
            "task_ids": task_ids,
        },
    )

    batch_summary: list[dict[str, Any]] = []
    for snapshot in snapshots:
        snapshot_name = snapshot.name
        print("──────────────────────────────────────────────────────────")
        print(f"Evaluating snapshot: {snapshot_name}")
        print(f"Skills dir         : {snapshot}")
        print("──────────────────────────────────────────────────────────")

        recorder = ExperimentRecorder(
            experiment_name=snapshot_name,
            base_dir=output_dir,
            config={
                "task": f"clwebbench:{args.env}",
                "mode": "snapshot_eval",
                "env": args.env,
                "split": args.split,
                "task_count": len(task_ids),
                "model": os.getenv("MODEL_ID", "gpt-4o"),
                "batch_size": args.batch_size,
                "max_turns": args.max_turns,
                "max_tokens": args.max_tokens,
                "output_preview_chars": args.output_preview_chars,
                "save_raw_output": args.save_raw_output,
                "skills_dir": str(snapshot),
                "reward_mode": args.reward_mode,
                "direct_eval": True,
            },
            save_messages=args.save_messages,
        )

        results: list[dict[str, Any]] = []
        result_by_ep: dict[int, dict[str, Any]] = {}
        batch_size = max(1, args.batch_size)
        for batch_start in range(0, len(task_ids), batch_size):
            batch = list(enumerate(task_ids[batch_start: batch_start + batch_size], start=batch_start + 1))
            if len(batch) > 1:
                print(f"  Batch {batch[0][0]}-{batch[-1][0]} ({len(batch)} workers)")
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                futures = [
                    pool.submit(
                        _run_direct_eval_task,
                        snapshot=snapshot,
                        task_id=task_id,
                        episode_id=idx,
                        env_name=args.env,
                        split=args.split,
                        reward_mode=args.reward_mode,
                        clwebbench_root=args.clwebbench_root or None,
                        max_turns=args.max_turns,
                        max_tokens=args.max_tokens,
                        output_preview_chars=args.output_preview_chars,
                        save_raw_output=args.save_raw_output,
                        save_messages=args.save_messages,
                    )
                    for idx, task_id in batch
                ]
                for future in as_completed(futures):
                    result = future.result()
                    result_by_ep[result["episode_id"]] = result
                    print(
                        f"  {result['episode_id']:>3}/{len(task_ids)} {result['task_id']:<18} "
                        f"score={result['score']:.3f} correct={result['correct']} "
                        f"frac={result['fractional_score']:.3f} "
                        f"matched={result['matched_points']}/{result['total_points']} "
                        f"{result['duration_sec']:.0f}s"
                        + (f" ERROR={result['error']}" if result.get("error") else "")
                    )
                    if result.get("raw_output_preview"):
                        preview = str(result["raw_output_preview"]).replace("\n", "\\n")
                        print(f"      raw: {preview[:args.output_preview_chars]}")

        for idx in range(1, len(task_ids) + 1):
            result = result_by_ep[idx]
            results.append(result)
            if not result.get("error"):
                reflection_stub = {
                    "outcome": {
                        "success": result["score"] >= 0.5,
                        "score": result["score"],
                        "source": "benchmark",
                        "evidence": [
                            f"task_id={result['task_id']}",
                            f"correct={result['correct']}",
                            f"details={result['details']}",
                        ],
                    },
                    "skills_loaded": [],
                    "mode": "snapshot_eval",
                    "direct_eval": True,
                }
                recorder.record_episode(
                    result["episode_id"],
                    result["trace_dict"],
                    reflection_stub,
                    result["duration_sec"],
                )

        recorder.finalize()
        avg = sum(item["score"] for item in results) / len(results)
        avg_fractional = sum(item["fractional_score"] for item in results) / len(results)
        num_correct = sum(1 for item in results if item["correct"])
        summary = {
            "snapshot": snapshot_name,
            "skills_dir": str(snapshot),
            "task_count": len(results),
            "avg_score": avg,
            "avg_fractional_score": avg_fractional,
            "num_correct": num_correct,
            "accuracy": num_correct / len(results) if results else 0.0,
            "results": results,
        }
        _write_json(output_dir / snapshot_name / "summary.json", summary)
        batch_summary.append({key: value for key, value in summary.items() if key != "results"})
        print(
            f"  Summary: avg_score={avg:.4f} "
            f"avg_fractional={avg_fractional:.4f} "
            f"accuracy={summary['accuracy']:.4f}"
        )
        print("")

    _write_json(output_dir / "summary.json", {"snapshots": batch_summary})
    print(f"Done. Results are under {output_dir}")


if __name__ == "__main__":
    main()
