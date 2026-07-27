"""CLI for sweeping task-history policies over one ICCL task pack."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import traceback
from datetime import datetime
from pathlib import Path

from cwb.agentlab.agents.iccl_agent import history_policy_label
from cwb.agentlab.agents.minimal_agent import DEFAULT_MODEL_KEY
from cwb.agentlab.iccl_runner import run_contextual_pack
from cwb.agentlab.run_smoke import _check_server
from cwb.agentlab.run_task_pack import select_pack_task_ids, shuffled_task_ids


def _parse_csv_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_csv_strings(raw: str) -> list[str]:
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def _parse_csv_urls(raw: str) -> list[str]:
    return [part.strip().rstrip("/") for part in raw.split(",") if part.strip()]


def _expand_run_configs(history_policies: list[str], history_k_values: list[int]) -> list[tuple[str, int]]:
    configs: list[tuple[str, int]] = []
    for policy in history_policies:
        if policy == "k":
            for history_k in history_k_values:
                configs.append((policy, history_k))
        else:
            # Non-K policies ignore history_k; keep it at 0 to avoid noisy ISO warnings.
            configs.append((policy, 0))
    return configs


def _resolve_server_urls(
    *,
    server_url: str,
    server_urls: list[str],
    n_configs: int,
    parallel: bool,
) -> list[str]:
    urls = server_urls or [server_url.rstrip("/")]

    if parallel:
        if n_configs > 1 and len(urls) == 1:
            raise ValueError(
                "Parallel ICCL sweep requires one distinct server URL per run config, "
                "because concurrent runs cannot safely share one mutable server state."
            )
        if len(urls) != n_configs:
            raise ValueError(
                f"Parallel ICCL sweep expected {n_configs} server URLs, got {len(urls)}: {urls}"
            )
        return urls

    if len(urls) == 1:
        return urls * n_configs
    if len(urls) == n_configs:
        return urls
    raise ValueError(
        f"Sequential ICCL sweep expected either 1 server URL or {n_configs}, got {len(urls)}: {urls}"
    )


def _task_numeric_suffix(task_id: str) -> int:
    suffix = task_id.rsplit("_", 1)[-1]
    try:
        return int(suffix)
    except ValueError as exc:
        raise ValueError(f"Task id {task_id!r} does not end with a numeric suffix.") from exc


def _filter_task_ids_by_range(
    task_ids: list[str],
    start_id: int | None,
    end_id: int | None,
) -> list[str]:
    if start_id is None and end_id is None:
        return list(task_ids)

    selected_start = start_id if start_id is not None else _task_numeric_suffix(task_ids[0])
    selected_end = end_id if end_id is not None else _task_numeric_suffix(task_ids[-1])
    if selected_start > selected_end:
        raise ValueError("--start-id must be less than or equal to --end-id.")

    filtered = [
        task_id
        for task_id in task_ids
        if selected_start <= _task_numeric_suffix(task_id) <= selected_end
    ]
    if not filtered:
        raise ValueError(f"No tasks selected for inclusive range {selected_start}-{selected_end}.")
    return filtered


def _run_one_config(kwargs: dict):
    # Internal sweep metadata keys (for ordering/reporting) must not leak
    # into run_contextual_pack keyword arguments.
    clean_kwargs = dict(kwargs)
    clean_kwargs.pop("config_index", None)
    return run_contextual_pack(**clean_kwargs)


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _safe_label(history_policy: str, history_k: int) -> str:
    return history_policy_label(history_policy, history_k).lower().replace("=", "")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep ICCL history policies.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument(
        "--server-urls",
        default="",
        help="Optional comma-separated server URLs. Required for parallel runs with multiple configs.",
    )
    parser.add_argument("--env", choices=("shopping", "corpdesk"), default="shopping")
    parser.add_argument("--pack-prefix", default="shop_iccl1_")
    parser.add_argument(
        "--start-id",
        type=int,
        default=None,
        help="Optional inclusive numeric task suffix lower bound.",
    )
    parser.add_argument(
        "--end-id",
        type=int,
        default=None,
        help="Optional inclusive numeric task suffix upper bound.",
    )
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--parallel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run sweep configs concurrently. Requires isolated server URLs for each config.",
    )
    parser.add_argument("--shuffle-seed", type=int, default=11)
    parser.add_argument("--history-policies", default="iso,k,full")
    parser.add_argument("--history-k-values", default="10")
    parser.add_argument("--history-axtree-max-lines", type=int, default=80)
    parser.add_argument("--reward-mode", choices=("binary", "fractional"), default="binary")
    parser.add_argument(
        "--memory-strategy",
        choices=("raw_history", "rolling_summary", "rag", "difficulty_gated_rag"),
        default="raw_history",
        help="Memory backend used by the agent. raw_history honors --history-policies / "
        "--history-k-values; the other strategies use --memory-options. "
        "Note: injected_overlap is task-parallel-safe and runs via "
        "cwb.agentlab.run_intervention_validate, not this sweep CLI.",
    )
    parser.add_argument(
        "--memory-options",
        default="{}",
        help="JSON dict of strategy hyperparameters. "
        "rolling_summary: {buffer_size, summary_max_tokens, summary_temperature}. "
        "rag: {embedding_model, top_k}. "
        "difficulty_gated_rag: {embedding_model, top_k, gate_max_tokens, "
        "gate_temperature, gate_retries, default_decision}.",
    )
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    history_policies = _parse_csv_strings(args.history_policies)
    history_k_values = _parse_csv_ints(args.history_k_values)
    configs = _expand_run_configs(history_policies, history_k_values or [10])
    try:
        memory_options = json.loads(args.memory_options or "{}")
        if not isinstance(memory_options, dict):
            raise ValueError("--memory-options must decode to a JSON object.")
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--memory-options is not valid JSON: {exc}") from None
    server_urls = _resolve_server_urls(
        server_url=args.server_url,
        server_urls=_parse_csv_urls(args.server_urls),
        n_configs=len(configs),
        parallel=args.parallel,
    )

    task_ids = select_pack_task_ids(args.pack_prefix, env=args.env)
    task_ids = _filter_task_ids_by_range(task_ids, args.start_id, args.end_id)
    if args.shuffle_seed >= 0:
        task_ids = shuffled_task_ids(task_ids, args.shuffle_seed)
    if not task_ids:
        raise ValueError("No tasks selected for ICCL sweep.")

    _preflight_server_urls(server_urls)

    sweep_root = _make_unique_sweep_root(Path(args.exp_root), args.run_name or "iccl-sweep")

    summaries = []
    curve_rows = []

    run_kwargs_list = []
    for index, ((history_policy, history_k), config_server_url) in enumerate(
        zip(configs, server_urls, strict=True),
        start=1,
    ):
        config_label = _safe_label(history_policy, history_k)
        config_run_name = f"{args.run_name or 'iccl-sweep'}-{config_label}"
        config_run_dir = sweep_root / f"{index:02d}_{config_run_name}"
        config_run_dir.mkdir(parents=True, exist_ok=True)
        run_kwargs_list.append(
            {
                "server_url": config_server_url,
                "env_name": args.env,
                "pack_prefix": args.pack_prefix,
                "model_key": args.model_key,
                "max_steps": args.max_steps,
                "headless": args.headless,
                "shuffle_seed": None,
                "exp_root": sweep_root,
                "history_policy": history_policy,
                "history_k": history_k,
                "history_axtree_max_lines": args.history_axtree_max_lines,
                "reward_mode": args.reward_mode,
                "task_ids_override": task_ids,
                "run_name": config_run_name,
                "run_dir": config_run_dir,
                "config_index": index,
                "memory_strategy": args.memory_strategy,
                "memory_options": memory_options,
            }
        )

    run_results = []
    failures: list[dict[str, str]] = []
    if args.parallel and len(run_kwargs_list) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(run_kwargs_list)) as executor:
            future_map = {
                executor.submit(_run_one_config, kwargs): kwargs
                for kwargs in run_kwargs_list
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
                    Path(kwargs["run_dir"]).mkdir(parents=True, exist_ok=True)
                    (Path(kwargs["run_dir"]) / "run_error.json").write_text(
                        json.dumps(failure, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
    else:
        for kwargs in run_kwargs_list:
            try:
                run_results.append((kwargs, _run_one_config(kwargs)))
            except Exception as exc:
                failure = {
                    "run_name": str(kwargs["run_name"]),
                    "run_dir": str(kwargs["run_dir"]),
                    "server_url": str(kwargs["server_url"]),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                Path(kwargs["run_dir"]).mkdir(parents=True, exist_ok=True)
                (Path(kwargs["run_dir"]) / "run_error.json").write_text(
                    json.dumps(failure, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
    run_results.sort(key=lambda pair: int(pair[0]["config_index"]))

    for kwargs, result in run_results:
        history_policy = kwargs["history_policy"]
        history_k = kwargs["history_k"]
        summary = result["summary"]
        summaries.append(summary)
        for row in result["results"]:
            curve_rows.append(
                {
                    "history_policy": history_policy,
                    "history_k": history_k,
                    "history_label": history_policy_label(history_policy, history_k),
                    "reward_mode": summary.get("reward_mode"),
                    "order": row["order"],
                    "task_id": row["task_id"],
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
                }
            )

    with (sweep_root / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "history_policy",
                "history_k",
                "history_label",
                "history_axtree_max_lines",
                "reward_mode",
                "avg_reward",
                "n_tasks",
                "max_prompt_input_tokens_seen",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "cost",
                "n_api_calls",
                "run_dir",
            ],
        )
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary.get(key) for key in writer.fieldnames})

    with (sweep_root / "sweep_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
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
            ],
        )
        writer.writeheader()
        for row in curve_rows:
            writer.writerow(row)

    (sweep_root / "sweep_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if failures:
        (sweep_root / "sweep_failures.json").write_text(
            json.dumps(failures, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        raise RuntimeError(
            "One or more sweep configs failed. "
            f"See {sweep_root / 'sweep_failures.json'} and each run_error.json for details."
        )
    print(f"Sweep directory: {sweep_root}")
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
