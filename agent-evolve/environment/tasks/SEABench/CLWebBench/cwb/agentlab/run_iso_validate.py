"""Parallel ISO-only validator for ICCL task packs.

Tasks are independent under ISO, so we shard the task list and run shards in
parallel on separate servers.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import traceback
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from cwb.agentlab.agents.minimal_agent import DEFAULT_MODEL_KEY
from cwb.agentlab.iccl_runner import run_contextual_pack
from cwb.agentlab.run_smoke import _check_server
from cwb.agentlab.run_task_pack import select_pack_task_ids, shuffled_task_ids


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _parse_csv_urls(raw: str) -> list[str]:
    return [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]


def _chunk_even(task_ids: list[str], n_chunks: int) -> list[list[str]]:
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive.")
    if not task_ids:
        return [[] for _ in range(n_chunks)]

    k, m = divmod(len(task_ids), n_chunks)
    chunks: list[list[str]] = []
    start = 0
    for idx in range(n_chunks):
        size = k + (1 if idx < m else 0)
        chunks.append(task_ids[start : start + size])
        start += size
    return chunks


def _build_port_series(base_url: str, n_workers: int) -> list[str]:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.port is None:
        raise ValueError(
            f"--server-url must include scheme/host/port, got {base_url!r}."
        )
    return [f"{parsed.scheme}://{parsed.hostname}:{parsed.port + idx}" for idx in range(n_workers)]


def _task_numeric_suffix(task_id: str) -> int:
    suffix = task_id.rsplit("_", 1)[-1]
    try:
        return int(suffix)
    except ValueError as exc:
        raise ValueError(f"Task id {task_id!r} does not end with a numeric suffix.") from exc


def _filter_task_ids_by_range(task_ids: list[str], start_id: int | None, end_id: int | None) -> list[str]:
    if start_id is None and end_id is None:
        return list(task_ids)

    selected_start = start_id if start_id is not None else _task_numeric_suffix(task_ids[0])
    selected_end = end_id if end_id is not None else _task_numeric_suffix(task_ids[-1])
    if selected_start > selected_end:
        raise ValueError("--start-id must be less than or equal to --end-id.")

    filtered = [task_id for task_id in task_ids if selected_start <= _task_numeric_suffix(task_id) <= selected_end]
    if not filtered:
        raise ValueError(f"No tasks selected for inclusive range {selected_start}-{selected_end}.")
    return filtered




def _make_unique_sweep_root(exp_root: Path, run_name: str) -> Path:
    base = exp_root / f"{_timestamp()}_{run_name}"
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = exp_root / f"{base.name}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _preflight_server_urls(server_urls: list[str]) -> None:
    failures: list[dict[str, str]] = []
    for server_url in sorted(set(server_urls)):
        try:
            _check_server(server_url)
        except Exception as exc:
            failures.append({"server_url": server_url, "error": str(exc)})
    if failures:
        raise RuntimeError(
            "Server preflight failed for one or more server URLs: "
            f"{json.dumps(failures, ensure_ascii=False)}"
        )


def _run_one_shard(kwargs: dict):
    clean = dict(kwargs)
    clean.pop("shard_index", None)
    return run_contextual_pack(**clean)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ISO validation in parallel by task shards.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument(
        "--server-urls",
        default="",
        help=(
            "Optional comma-separated server URLs. "
            "If omitted, uses a contiguous port range from --server-url."
        ),
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--env", choices=("shopping", "corpdesk"), default="corpdesk")
    parser.add_argument("--pack-prefix", default="corpdesk_v1_")
    parser.add_argument("--start-id", type=int, default=None, help="Optional inclusive numeric task suffix lower bound.")
    parser.add_argument("--end-id", type=int, default=None, help="Optional inclusive numeric task suffix upper bound.")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=-1,
        help="Set >=0 for deterministic pre-shuffle. Use -1 to keep task order.",
    )
    parser.add_argument("--history-axtree-max-lines", type=int, default=10)
    parser.add_argument("--reward-mode", choices=("binary", "fractional"), default="fractional")
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive.")

    task_ids = select_pack_task_ids(args.pack_prefix, env=args.env)
    task_ids = _filter_task_ids_by_range(task_ids, args.start_id, args.end_id)
    if args.shuffle_seed >= 0:
        task_ids = shuffled_task_ids(task_ids, args.shuffle_seed)
    if not task_ids:
        raise ValueError("No tasks selected for ISO validation.")

    if args.server_urls:
        server_urls = _parse_csv_urls(args.server_urls)
        if len(server_urls) != args.workers:
            raise ValueError(
                f"--server-urls count {len(server_urls)} must equal --workers {args.workers}."
            )
    else:
        server_urls = _build_port_series(args.server_url, args.workers)

    _preflight_server_urls(server_urls)

    sweep_root = _make_unique_sweep_root(
        Path(args.exp_root), args.run_name or f"{args.env}-iso-validate"
    )
    chunks = _chunk_even(task_ids, args.workers)

    run_kwargs_list: list[dict] = []
    for shard_index, (server_url, shard_task_ids) in enumerate(
        zip(server_urls, chunks, strict=True), start=1
    ):
        shard_run_name = f"{args.run_name or f'{args.env}-iso-validate'}-shard{shard_index:02d}"
        shard_run_dir = sweep_root / f"{shard_index:02d}_{shard_run_name}"
        shard_run_dir.mkdir(parents=True, exist_ok=True)
        run_kwargs_list.append(
            {
                "server_url": server_url,
                "env_name": args.env,
                "pack_prefix": args.pack_prefix,
                "model_key": args.model_key,
                "max_steps": args.max_steps,
                "headless": args.headless,
                "shuffle_seed": None,
                "exp_root": sweep_root,
                "history_policy": "iso",
                "history_k": 0,
                "history_axtree_max_lines": args.history_axtree_max_lines,
                "reward_mode": args.reward_mode,
                "task_ids_override": shard_task_ids,
                "run_name": shard_run_name,
                "run_dir": shard_run_dir,
                "shard_index": shard_index,
            }
        )

    run_results: list[tuple[dict, dict]] = []
    failures: list[dict[str, str]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(_run_one_shard, kwargs): kwargs
            for kwargs in run_kwargs_list
            if kwargs["task_ids_override"]
        }
        for future in concurrent.futures.as_completed(future_map):
            kwargs = future_map[future]
            try:
                run_results.append((kwargs, future.result()))
            except Exception as exc:
                failure = {
                    "run_name": str(kwargs["run_name"]),
                    "run_dir": str(kwargs["run_dir"]),
                    "server_url": str(kwargs["server_url"]),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                (Path(kwargs["run_dir"]) / "run_error.json").write_text(
                    json.dumps(failure, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

    run_results.sort(key=lambda pair: int(pair[0]["shard_index"]))

    global_order_map = {task_id: idx for idx, task_id in enumerate(task_ids, start=1)}
    curve_rows: list[dict] = []
    for kwargs, result in run_results:
        summary = result["summary"]
        for row in result["results"]:
            task_id = row["task_id"]
            curve_rows.append(
                {
                    "history_policy": "iso",
                    "history_k": 0,
                    "history_label": "ISO",
                    "reward_mode": summary.get("reward_mode"),
                    "order": global_order_map[task_id],
                    "task_id": task_id,
                    "reward": row["reward"],
                    "matched_points": row.get("matched_points"),
                    "total_points": row.get("total_points"),
                    "actual_retained_tasks": row["actual_retained_tasks"],
                    "max_prompt_input_tokens_seen": row["max_prompt_input_tokens_seen"],
                    "input_tokens": row.get("input_tokens", 0),
                    "output_tokens": row.get("output_tokens", 0),
                    "total_tokens": row.get("total_tokens", 0),
                    "cost": row.get("cost", 0.0),
                    "n_api_calls": row.get("n_api_calls", 0),
                    "server_url": summary.get("server_url"),
                    "run_dir": summary.get("run_dir"),
                }
            )

    curve_rows.sort(key=lambda row: int(row["order"]))
    rewards = [float(row["reward"]) for row in curve_rows]
    input_tokens = int(sum(float(row.get("input_tokens") or 0) for row in curve_rows))
    output_tokens = int(sum(float(row.get("output_tokens") or 0) for row in curve_rows))

    summary = {
        "mode": "iso_parallel_validate",
        "env": args.env,
        "pack_prefix": args.pack_prefix,
        "start_id": args.start_id,
        "end_id": args.end_id,
        "model_key": args.model_key,
        "reward_mode": args.reward_mode,
        "history_policy": "iso",
        "workers": args.workers,
        "server_urls": server_urls,
        "shuffle_seed": args.shuffle_seed,
        "n_tasks": len(task_ids),
        "n_finished_tasks": len(curve_rows),
        "avg_reward": (sum(rewards) / len(rewards)) if rewards else 0.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(sum(float(row.get("total_tokens") or 0) for row in curve_rows) or (input_tokens + output_tokens)),
        "cost": sum(float(row.get("cost") or 0.0) for row in curve_rows),
        "n_api_calls": int(sum(float(row.get("n_api_calls") or 0) for row in curve_rows)),
        "run_dir": str(sweep_root),
    }

    try:
        summary_fieldnames = [
            "mode",
            "env",
            "pack_prefix",
            "model_key",
            "reward_mode",
            "history_policy",
            "workers",
            "server_urls",
            "shuffle_seed",
            "n_tasks",
            "n_finished_tasks",
            "avg_reward",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cost",
            "n_api_calls",
            "run_dir",
        ]
        with (sweep_root / "iso_parallel_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    key: (
                        json.dumps(summary.get(key), ensure_ascii=False)
                        if key == "server_urls"
                        else summary.get(key)
                    )
                    for key in summary_fieldnames
                }
            )

        curve_fieldnames = [
            "history_policy",
            "history_k",
            "history_label",
            "reward_mode",
            "order",
            "task_id",
            "reward",
            "matched_points",
            "total_points",
            "actual_retained_tasks",
            "max_prompt_input_tokens_seen",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cost",
            "n_api_calls",
            "server_url",
            "run_dir",
        ]
        with (sweep_root / "sweep_curves.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=curve_fieldnames)
            writer.writeheader()
            for row in curve_rows:
                writer.writerow({key: row.get(key) for key in curve_fieldnames})

        (sweep_root / "iso_parallel_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        aggregate_error = {
            "run_dir": str(sweep_root),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        (sweep_root / "iso_parallel_aggregate_error.json").write_text(
            json.dumps(aggregate_error, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        raise
    if failures:
        (sweep_root / "iso_parallel_failures.json").write_text(
            json.dumps(failures, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        raise RuntimeError(
            "One or more ISO shards failed. "
            f"See {sweep_root / 'iso_parallel_failures.json'} and each shard run_error.json for details."
        )

    print(f"ISO parallel run directory: {sweep_root}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
