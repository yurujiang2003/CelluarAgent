"""Parallel atom-overlap intervention runner.

Mirror of ``run_iso_validate.py``: tasks are independent under the
``injected_overlap`` memory strategy (per-task context comes from a
fixed offline corpus, not from in-run prior tasks), so the task list
can be sharded across N workers — one worker per dedicated server URL.

Each cell of the intervention experiment is one invocation of this
script, parameterised by (history_k, selection):

  python -m cwb.agentlab.run_intervention_validate \\
      --env corpdesk --pack-prefix corpdesk_v1_ \\
      --history-k 15 --selection max_overlap \\
      --corpus-path analysis/intervention_corpus.json \\
      --workers 4 ...

The ``run_corpdesk_intervention.sh`` / ``run_shop_intervention.sh``
wrappers iterate over (selection, history_k) combinations and call
this script once per combination.

Implementation parity with ``run_iso_validate.py`` is intentional —
shard chunking, server URL preflight, sweep_root layout, and the
``sweep_curves.csv`` schema are copied so downstream analysis scripts
(``coverage_within_task.py``, ``pollution_within_task.py``) read
intervention runs the same way they read sweep / iso-validate runs.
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


# Strategies that are safe to task-parallelise. Only those whose per-task
# context is a deterministic function of (current task + offline corpus)
# qualify; anything that accumulates in-run state (raw_history, RAG,
# rolling_summary, difficulty_gated_rag) does NOT.
_TASK_PARALLEL_SAFE_STRATEGIES = frozenset({"injected_overlap"})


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
    return [
        f"{parsed.scheme}://{parsed.hostname}:{parsed.port + idx}"
        for idx in range(n_workers)
    ]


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
    filtered = [
        task_id for task_id in task_ids
        if selected_start <= _task_numeric_suffix(task_id) <= selected_end
    ]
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


def _resolve_corpus_path(raw: str) -> str:
    """Make corpus_path absolute so worker subprocesses with different CWDs
    still find it."""
    p = Path(raw)
    if not p.is_absolute():
        # Try CWD then repo-root-relative.
        for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
            candidate = (base / p).resolve()
            if candidate.exists():
                p = candidate
                break
        else:
            p = (Path.cwd() / p).resolve()
    if not p.exists():
        raise FileNotFoundError(
            f"Intervention corpus not found at {p}. "
            "Build it first: `python scripts/build_intervention_corpus.py`."
        )
    return str(p)


def _run_one_shard(kwargs: dict):
    """Worker entrypoint. Strips sweep-private metadata before delegating to
    the standard sequential runner — the runner happily takes a chunked
    ``task_ids_override`` and writes per-task task_result.json into the
    shard's run_dir. Aggregation across shards is done in the main process."""
    clean = dict(kwargs)
    clean.pop("shard_index", None)
    return run_contextual_pack(**clean)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument(
        "--server-urls",
        default="",
        help="Comma-separated server URLs (one per worker). "
        "If omitted, derived from --server-url by stepping the port.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env", choices=("shopping", "corpdesk"), default="corpdesk")
    parser.add_argument("--pack-prefix", default="corpdesk_v1_")
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--shuffle-seed", type=int, default=-1,
        help="Set >=0 for deterministic pre-shuffle. Use -1 to keep task order.",
    )
    parser.add_argument("--history-axtree-max-lines", type=int, default=10)
    parser.add_argument("--reward-mode", choices=("binary", "fractional"), default="fractional")
    # Intervention-specific:
    parser.add_argument(
        "--history-k", type=int, required=True,
        help="History size k (== InjectedOverlapMemory.top_k).",
    )
    parser.add_argument(
        "--selection",
        choices=("max_overlap", "min_overlap", "random_overlap"),
        required=True,
        help="Atom-overlap ranking direction for InjectedOverlapMemory: "
             "max_overlap (high coverage), min_overlap (low coverage), "
             "random_overlap (control arm — random sampling, no overlap ranking).",
    )
    parser.add_argument(
        "--corpus-path",
        required=True,
        help="Path to intervention_corpus.json built via "
        "scripts/build_intervention_corpus.py.",
    )
    parser.add_argument(
        "--memory-strategy",
        default="injected_overlap",
        choices=tuple(_TASK_PARALLEL_SAFE_STRATEGIES),
        help="Only stateless strategies are allowed for task-parallel runs.",
    )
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
    if args.memory_strategy not in _TASK_PARALLEL_SAFE_STRATEGIES:
        raise ValueError(
            f"--memory-strategy={args.memory_strategy!r} is not task-parallel-safe. "
            f"Allowed: {sorted(_TASK_PARALLEL_SAFE_STRATEGIES)}."
        )

    corpus_path_abs = _resolve_corpus_path(args.corpus_path)

    task_ids = select_pack_task_ids(args.pack_prefix, env=args.env)
    task_ids = _filter_task_ids_by_range(task_ids, args.start_id, args.end_id)
    if args.shuffle_seed >= 0:
        task_ids = shuffled_task_ids(task_ids, args.shuffle_seed)
    if not task_ids:
        raise ValueError("No tasks selected for intervention run.")

    if args.server_urls:
        server_urls = _parse_csv_urls(args.server_urls)
        if len(server_urls) != args.workers:
            raise ValueError(
                f"--server-urls count {len(server_urls)} must equal --workers {args.workers}."
            )
    else:
        server_urls = _build_port_series(args.server_url, args.workers)

    if len(set(server_urls)) != len(server_urls):
        raise ValueError(
            f"Server URLs must be distinct across workers; got {server_urls}"
        )

    _preflight_server_urls(server_urls)

    history_label = f"K{args.history_k}-{args.selection}"
    default_run_name = (
        f"{args.env}-intervention-k{args.history_k}-{args.selection}"
    )
    sweep_root = _make_unique_sweep_root(
        Path(args.exp_root), args.run_name or default_run_name
    )
    chunks = _chunk_even(task_ids, args.workers)

    memory_options = {
        "corpus_path": corpus_path_abs,
        "selection": args.selection,
        "top_k": args.history_k,
    }

    run_kwargs_list: list[dict] = []
    for shard_index, (server_url, shard_task_ids) in enumerate(
        zip(server_urls, chunks, strict=True), start=1
    ):
        shard_run_name = (
            f"{args.run_name or default_run_name}-shard{shard_index:02d}"
        )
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
                "history_policy": "k",
                "history_k": args.history_k,
                "history_axtree_max_lines": args.history_axtree_max_lines,
                "reward_mode": args.reward_mode,
                "task_ids_override": shard_task_ids,
                "run_name": shard_run_name,
                "run_dir": shard_run_dir,
                "shard_index": shard_index,
                "memory_strategy": args.memory_strategy,
                "memory_options": dict(memory_options),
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
                    "history_policy": "k",
                    "history_k": args.history_k,
                    "history_label": history_label,
                    "selection": args.selection,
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
        "mode": "intervention_parallel",
        "env": args.env,
        "pack_prefix": args.pack_prefix,
        "start_id": args.start_id,
        "end_id": args.end_id,
        "model_key": args.model_key,
        "reward_mode": args.reward_mode,
        "history_policy": "k",
        "history_k": args.history_k,
        "history_label": history_label,
        "memory_strategy": args.memory_strategy,
        "memory_options": memory_options,
        "selection": args.selection,
        "workers": args.workers,
        "server_urls": server_urls,
        "shuffle_seed": args.shuffle_seed,
        "n_tasks": len(task_ids),
        "n_finished_tasks": len(curve_rows),
        "task_order": task_ids,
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
            "mode", "env", "pack_prefix", "model_key", "reward_mode",
            "history_policy", "history_k", "history_label", "memory_strategy",
            "selection", "workers", "server_urls", "shuffle_seed",
            "n_tasks", "n_finished_tasks", "avg_reward", "input_tokens",
            "output_tokens", "total_tokens", "cost", "n_api_calls", "run_dir",
        ]
        with (sweep_root / "intervention_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fieldnames)
            writer.writeheader()
            writer.writerow(
                {
                    key: (
                        json.dumps(summary.get(key), ensure_ascii=False)
                        if key in {"server_urls"}
                        else summary.get(key)
                    )
                    for key in summary_fieldnames
                }
            )

        # Mirror sweep_curves.csv schema so coverage_within_task.py /
        # pollution_within_task.py can ingest these runs without changes.
        # Note: history_label == "K15-max_overlap" (not "K=15") so the
        # existing `add_difficulty_bin` (keyed by ISO baseline reward) and
        # cell-grouping (model × env) still work; the label only affects
        # display.
        curve_fieldnames = [
            "history_policy", "history_k", "history_label", "selection",
            "reward_mode", "order", "task_id", "reward",
            "matched_points", "total_points", "actual_retained_tasks",
            "max_prompt_input_tokens_seen", "input_tokens", "output_tokens",
            "total_tokens", "cost", "n_api_calls", "server_url", "run_dir",
        ]
        with (sweep_root / "sweep_curves.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=curve_fieldnames)
            writer.writeheader()
            for row in curve_rows:
                writer.writerow({key: row.get(key) for key in curve_fieldnames})

        (sweep_root / "intervention_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Drop a small per-cell summary.json mimicking iccl-sweep cells, so
        # coverage_within_task.py / pollution_within_task.py can pick this
        # run up via the same `summary.json + task_results.json` loader they
        # already use for sweep cells.
        cell_summary = {
            "env": args.env,
            "pack_prefix": args.pack_prefix,
            "model_key": args.model_key,
            "memory_strategy": args.memory_strategy,
            "memory_options": memory_options,
            "history_policy": "k",
            "history_k": args.history_k,
            "history_label": history_label,
            "selection": args.selection,
            "reward_mode": args.reward_mode,
            "shuffle_seed": args.shuffle_seed,
            "task_order": task_ids,
            "avg_reward": summary["avg_reward"],
            "n_tasks": len(task_ids),
            "input_tokens": summary["input_tokens"],
            "output_tokens": summary["output_tokens"],
            "total_tokens": summary["total_tokens"],
            "cost": summary["cost"],
            "n_api_calls": summary["n_api_calls"],
            "run_dir": str(sweep_root),
        }
        (sweep_root / "summary.json").write_text(
            json.dumps(cell_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        aggregate_error = {
            "run_dir": str(sweep_root),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        (sweep_root / "intervention_aggregate_error.json").write_text(
            json.dumps(aggregate_error, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        raise

    if failures:
        (sweep_root / "intervention_failures.json").write_text(
            json.dumps(failures, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        raise RuntimeError(
            "One or more intervention shards failed. "
            f"See {sweep_root / 'intervention_failures.json'} and each shard run_error.json for details."
        )

    print(f"Intervention run directory: {sweep_root}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
