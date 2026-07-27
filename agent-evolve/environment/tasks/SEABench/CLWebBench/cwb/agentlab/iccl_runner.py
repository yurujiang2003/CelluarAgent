"""Sequential ICCL runner for persistent-context CWB experiments."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.agents.iccl_agent import (
    CWBContextualGroundedAgentArgs,
    history_policy_label,
)
from cwb.agentlab.run_task_pack import select_pack_task_ids, shuffled_task_ids
from cwb.agentlab.run_smoke import _check_server, _require_openrouter_if_needed
from cwb.browsergym import register_all

ensure_agentlab_available()

from agentlab.experiments.loop import EnvArgs


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _make_run_dir(exp_root: Path, run_name: str) -> Path:
    run_dir = exp_root / f"{_timestamp()}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _numeric_stat(stats: dict, key: str, default: float = 0.0) -> float:
    value = stats.get(key, default)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_step_token_stats(stats: dict) -> None:
    input_tokens = _numeric_stat(stats, "input_tokens")
    output_tokens = _numeric_stat(stats, "output_tokens")
    if "total_tokens" not in stats:
        stats["total_tokens"] = int(input_tokens + output_tokens)
    if "n_api_calls" not in stats:
        stats["n_api_calls"] = int(_numeric_stat(stats, "n_retry", 0) + 1) if (input_tokens or output_tokens) else 0


def _sum_step_stats(step_logs: list[dict], key: str) -> float:
    return sum(
        _numeric_stat(log.get("agent_stats", {}), key)
        for log in step_logs
    )


def _token_totals_from_steps(step_logs: list[dict]) -> dict[str, float | int]:
    input_tokens = int(_sum_step_stats(step_logs, "input_tokens"))
    output_tokens = int(_sum_step_stats(step_logs, "output_tokens"))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(_sum_step_stats(step_logs, "total_tokens") or (input_tokens + output_tokens)),
        "cost": _sum_step_stats(step_logs, "cost"),
        "n_api_calls": int(_sum_step_stats(step_logs, "n_api_calls")),
    }


def _token_totals_from_metadata(metadata: dict | None) -> dict[str, float | int]:
    metadata = metadata or {}
    input_tokens = int(_numeric_stat(metadata, "input_tokens"))
    output_tokens = int(_numeric_stat(metadata, "output_tokens"))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(_numeric_stat(metadata, "total_tokens") or (input_tokens + output_tokens)),
        "cost": _numeric_stat(metadata, "cost"),
        "n_api_calls": int(_numeric_stat(metadata, "n_api_calls")),
    }


def _combine_token_totals(*totals: dict[str, float | int]) -> dict[str, float | int]:
    input_tokens = int(sum(_numeric_stat(total, "input_tokens") for total in totals))
    output_tokens = int(sum(_numeric_stat(total, "output_tokens") for total in totals))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(sum(_numeric_stat(total, "total_tokens") for total in totals) or (input_tokens + output_tokens)),
        "cost": sum(_numeric_stat(total, "cost") for total in totals),
        "n_api_calls": int(sum(_numeric_stat(total, "n_api_calls") for total in totals)),
    }


def _token_totals_from_results(results: list[dict]) -> dict[str, float | int]:
    input_tokens = int(sum(_numeric_stat(row, "input_tokens") for row in results))
    output_tokens = int(sum(_numeric_stat(row, "output_tokens") for row in results))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(sum(_numeric_stat(row, "total_tokens") for row in results) or (input_tokens + output_tokens)),
        "cost": sum(_numeric_stat(row, "cost") for row in results),
        "n_api_calls": int(sum(_numeric_stat(row, "n_api_calls") for row in results)),
    }


def run_contextual_pack(
    *,
    server_url: str,
    env_name: str,
    pack_prefix: str,
    model_key: str,
    max_steps: int,
    headless: bool,
    shuffle_seed: int | None,
    exp_root: str | Path,
    history_policy: str,
    history_k: int,
    history_axtree_max_lines: int,
    reward_mode: str,
    task_ids_override: list[str] | None = None,
    run_name: str | None = None,
    run_dir: str | Path | None = None,
    memory_strategy: str = "raw_history",
    memory_options: dict | None = None,
) -> dict[str, Any]:
    _require_openrouter_if_needed(model_key)
    _check_server(server_url)

    if task_ids_override is not None:
        task_ids = list(task_ids_override)
    else:
        task_ids = select_pack_task_ids(pack_prefix, env=env_name)
        if shuffle_seed is not None and shuffle_seed >= 0:
            task_ids = shuffled_task_ids(task_ids, shuffle_seed)

    register_all(server_url)

    exp_root = Path(exp_root)
    history_label = history_policy_label(history_policy, history_k)
    run_label = run_name or (
        f"iccl-{env_name}-{pack_prefix.rstrip('_')}-{history_label.lower().replace('=', '')}"
    )
    if run_dir is None:
        run_dir = _make_run_dir(exp_root, run_label)
    else:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

    agent_args = CWBContextualGroundedAgentArgs(
        model_key=model_key,
        history_policy=history_policy,
        history_k=history_k,
        history_axtree_max_lines=history_axtree_max_lines,
        memory_strategy=memory_strategy,
        memory_options=dict(memory_options or {}),
    )
    agent_args.prepare()
    agent = agent_args.make_agent()

    results: list[dict[str, Any]] = []
    rewards: list[float] = []

    try:
        for order, task_id in enumerate(task_ids, start=1):
            full_task_name = f"cwb.{task_id}"
            task_dir = run_dir / f"{order:03d}_{task_id}"
            task_dir.mkdir(parents=True, exist_ok=True)

            env_args = EnvArgs(
                task_name=full_task_name,
                task_seed=0,
                max_steps=max_steps,
                headless=headless,
                task_kwargs={"reward_mode": reward_mode},
            )
            env = env_args.make_env(
                action_mapping=agent.action_set.to_python_code,
                exp_dir=task_dir,
                use_raw_page_output=False,
            )

            try:
                raw_obs, _ = env.reset(seed=0)
                obs = agent.obs_preprocessor(raw_obs)
                goal_text = obs.get("goal_text", "")
                agent.start_task(instruction=goal_text)

                task_info: dict[str, Any] = {}
                reward = 0.0
                terminated = False
                truncated = False
                step_logs: list[dict[str, Any]] = []

                while not (terminated or truncated):
                    action, agent_info = agent.get_action(obs.copy())
                    agent_stats = dict(getattr(agent_info, "stats", {}) or {})
                    _normalize_step_token_stats(agent_stats)
                    extra_info = dict(getattr(agent_info, "extra_info", {}) or {})
                    # Pull the memory rendering's per-step metadata (e.g.
                    # RAG's retrieved task list with cosine scores) out of
                    # extra_info so it lands on disk in step_logs.
                    step_memory_metadata = extra_info.get("memory_metadata") or {}
                    step_log = {
                        "step": len(step_logs) + 1,
                        "url": obs.get("url", ""),
                        "title": obs.get("title", ""),
                        "action": action,
                        "reasoning": getattr(agent_info, "think", "") or "",
                        "agent_stats": agent_stats,
                        "memory_metadata": step_memory_metadata,
                    }
                    if action is None:
                        truncated = True
                        step_logs.append(step_log)
                        break

                    raw_obs, reward, terminated, truncated, info = env.step(action)
                    obs = agent.obs_preprocessor(raw_obs)
                    task_info = dict(info.get("task_info", {}) or task_info)
                    step_log["post_url"] = obs.get("url", "")
                    step_log["last_action_error"] = obs.get("last_action_error", "")
                    step_log["reward"] = reward
                    step_log["terminated"] = terminated
                    step_log["truncated"] = truncated
                    step_logs.append(step_log)

                history_record = agent.complete_task()
                memory_update_metadata = getattr(
                    agent.memory, "last_update_metadata", None
                )

                rewards.append(float(reward))
                max_prompt_input_tokens_seen = max(
                    (
                        log.get("agent_stats", {}).get("prompt_input_tokens", 0)
                        for log in step_logs
                    ),
                    default=0,
                )
                actual_retained_tasks = (
                    step_logs[-1].get("agent_stats", {}).get("actual_retained_tasks", 0)
                    if step_logs
                    else 0
                )
                max_dropped_history_tasks = max(
                    (
                        log.get("agent_stats", {}).get("dropped_history_tasks", 0)
                        for log in step_logs
                    ),
                    default=0,
                )
                min_retained_history_tasks = min(
                    (
                        log.get("agent_stats", {}).get("actual_retained_tasks", 0)
                        for log in step_logs
                    ),
                    default=0,
                )
                token_totals = _combine_token_totals(
                    _token_totals_from_steps(step_logs),
                    _token_totals_from_metadata(memory_update_metadata),
                )
                task_result = {
                    "order": order,
                    "task_id": task_id,
                    "task_name": full_task_name,
                    "reward": float(reward),
                    "correct": bool(task_info.get("correct", reward > 0)),
                    "details": task_info.get("details", ""),
                    "terminated": terminated,
                    "truncated": truncated,
                    "n_steps": len(step_logs),
                    "history_policy": history_policy,
                    "history_k": history_k,
                    "history_label": history_label,
                    "history_axtree_max_lines": history_axtree_max_lines,
                    "reward_mode": reward_mode,
                    "task_history_records_after_task": len(agent.task_history),
                    "actual_retained_tasks": actual_retained_tasks,
                    "min_retained_history_tasks": min_retained_history_tasks,
                    "max_dropped_history_tasks": max_dropped_history_tasks,
                    "max_prompt_input_tokens_seen": max_prompt_input_tokens_seen,
                    **token_totals,
                    "matched_points": task_info.get("matched_points"),
                    "total_points": task_info.get("total_points"),
                }
                results.append(task_result)
                task_dir.mkdir(parents=True, exist_ok=True)
                _write_json(
                    task_dir / "task_result.json",
                    {
                        **task_result,
                        "step_logs": step_logs,
                        "history_record": asdict(history_record),
                        "memory_update_metadata": memory_update_metadata,
                    },
                )
            finally:
                env.close()
    finally:
        agent_args.close()

    avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
    run_token_totals = _token_totals_from_results(results)
    summary = {
        "server_url": server_url,
        "env": env_name,
        "pack_prefix": pack_prefix,
        "model_key": model_key,
        "memory_strategy": memory_strategy,
        "memory_options": dict(memory_options or {}),
        "history_policy": history_policy,
        "history_k": history_k,
        "history_label": history_label,
        "history_axtree_max_lines": history_axtree_max_lines,
        "reward_mode": reward_mode,
        "shuffle_seed": shuffle_seed,
        "task_order": task_ids,
        "avg_reward": avg_reward,
        "n_tasks": len(task_ids),
        "run_dir": str(run_dir),
        "max_model_input_tokens": getattr(agent.chat_model_args, "max_input_tokens", None),
        "max_prompt_input_tokens_seen": max(
            (row.get("max_prompt_input_tokens_seen", 0) for row in results),
            default=0,
        ),
        **run_token_totals,
    }

    with (run_dir / "task_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "order",
                "task_id",
                "task_name",
                "reward",
                "correct",
                "details",
                "terminated",
                "truncated",
                "n_steps",
                "history_policy",
                "history_k",
                "history_label",
                "history_axtree_max_lines",
                "reward_mode",
                "task_history_records_after_task",
                "actual_retained_tasks",
                "min_retained_history_tasks",
                "max_dropped_history_tasks",
                "max_prompt_input_tokens_seen",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "cost",
                "n_api_calls",
                "matched_points",
                "total_points",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    _write_json(run_dir / "summary.json", summary)
    _write_json(run_dir / "task_results.json", results)
    return {"summary": summary, "results": results}
