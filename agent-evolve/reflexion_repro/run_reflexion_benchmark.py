#!/usr/bin/env python3
"""
Reflexion-style baseline runner (Shinn et al. 2023, arXiv:2303.11366).

Per-task verbal RL: for each test episode, run up to N trials. After each
unsuccessful trial, an LLM reflects on the trajectory and emits a concise
self-improvement note. Notes are accumulated into a rolling memory window
(last K entries) and prepended to the agent's extra_prompt for the next trial.
The episode's recorded score is the best across trials (or first success).

No train pool — Reflexion is purely per-task.

Mirrors textgrad_repro / gepa_repro file structure: same CLI shape, same
empty_skills_dir convention, same BenchmarkAdapter bridge to agent-evolve
runtime. Only the optimization scheme differs.

Usage (run from agent-evolve/):

  python reflexion_repro/run_reflexion_benchmark.py \\
    --benchmark terminal_bench \\
    --eval-episodes 88 \\
    --num-trials 5 \\
    --memory-window 3 \\
    --max-turns 50

Reflection LLM defaults to the agent's LLM (MODEL_ID env var). Override
with --reflection-engine.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(AGENT_EVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_EVOLVE_ROOT))

from reflexion_repro.benchmark_adapters import (
    EpisodeResult,
    make_adapter,
    run_episodes_for_prompt,
)

DEFAULT_PROMPTS = {
    "omni_math": (
        "Use env_observe immediately, solve carefully, and verify the final expression format "
        "before calling env_step(answer=...). Favor exact symbolic answers when possible."
    ),
    "terminal_bench": (
        "Inspect the repo and tests quickly, make the smallest viable change, and avoid risky "
        "refactors. Use submit only after the task is genuinely ready."
    ),
    "swebench": (
        "Localize the bug before editing, make the narrowest patch that addresses the issue, "
        "and prefer evidence from tests, stack traces, and targeted file inspection."
    ),
    "clwebbench": (
        "Read the action schema carefully, submit strict JSON only, and ensure the response "
        "matches the required state keys for the current environment."
    ),
    "ifbench": (
        "Read every constraint in the prompt's instruction list before composing, satisfy each one "
        "literally (the verifier is deterministic Python — exact word counts, keyword presence, "
        "character-level format), and submit ONLY the answer text via env_step(answer=...) with no "
        "preamble, code fences, or markdown decoration."
    ),
}


REFLECTION_SYSTEM_PROMPT = (
    "You are an advanced reasoning agent that improves through self-reflection. "
    "You will be shown a previous attempt at a task that was unsuccessful. "
    "Diagnose the failure mode and emit a concise, actionable self-improvement note "
    "(max 100 words). Focus on strategy / verification / format errors, not solution. "
    "Do NOT solve the task. Output the reflection as plain prose, no JSON or markdown."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reflexion (Shinn 2023) prompt-loop baseline for agent-evolve benchmarks.",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["omni_math", "terminal_bench", "swebench", "clwebbench", "ifbench", "ifeval", "alpaca_eval", "alpaca_eval_2"],
    )
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--validation-episodes", type=int, default=None)
    parser.add_argument("--test-episodes", type=int, default=None)
    parser.add_argument("--omni-validation-episodes", type=int, default=10)
    parser.add_argument("--num-trials", type=int, default=5,
                        help="N trials per task (paper recommends 6-12; we default to 5).")
    parser.add_argument("--memory-window", type=int, default=3,
                        help="Number of last reflections to include in extra_prompt.")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--pool", default="test",
                        help="Which held-out subset to evaluate on. Standard values: "
                             "val, test, full. For SWE-Bench, also accepts the "
                             "concrete pool names listed in "
                             "SWEBenchAdapter._SUPPORTED_POOLS (e.g. 'val_small15', "
                             "'val_test35', 'ood_val'). The adapter validates the "
                             "value at runtime.")
    parser.add_argument("--success-threshold", type=float, default=1.0,
                        help="Stop trial loop early if score >= threshold. Default 1.0 "
                             "(only full success early-stops); lower for partial-credit benchmarks.")
    parser.add_argument("--reflection-engine", default=None,
                        help="Model id for reflection LLM. Default: MODEL_ID env var.")
    parser.add_argument("--reflection-max-tokens", type=int, default=8000,
                        help="Aligned with project main agent max_tokens=8000 in agent/loop.py:304. "
                             "Reasoning models (GLM-5.1 etc.) need this headroom; non-reasoning "
                             "models will simply not use the unused budget.")
    parser.add_argument("--output-dir", type=Path,
                        default=AGENT_EVOLVE_ROOT / "reflexion_runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--initial-prompt-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clwebbench-env", default=os.getenv("CLWEBBENCH_ENV", "corpdesk"))
    parser.add_argument("--cl-train-size", type=int, default=50)
    parser.add_argument("--cl-eval-size", type=int, default=20)
    parser.add_argument(
        "--task-max-workers", type=int, default=1,
        help="Run distinct evaluation tasks in parallel via ProcessPoolExecutor "
             "(each worker owns the full trial-loop for one task). Trials *within* "
             "a task remain serial because trial N depends on the reflection from "
             "trial N-1. Default 1 (sequential, identical to legacy). SWE-Bench "
             "safe: each worker creates its own adapter / Docker session.",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Per-(pool, episode, prompt+max_turns) JSON cache directory. "
             "Defaults to <run_dir>/episode_cache so re-running the script "
             "skips already-completed trials (resume).",
    )
    return parser.parse_args()


def default_initial_prompt(benchmark: str) -> str:
    return DEFAULT_PROMPTS[benchmark]


def load_initial_prompt(args: argparse.Namespace) -> str:
    if args.initial_prompt_file is not None:
        return args.initial_prompt_file.read_text(encoding="utf-8").strip()
    return default_initial_prompt(args.benchmark)


def call_reflection_llm(
    *,
    task_prompt: str,
    trace_summary: str,
    score: float,
    status_line: str,
    model: str,
    max_tokens: int,
) -> str:
    """One-shot LLM call producing a Reflexion-style reflection note."""
    from agent.llm_provider import ChatCompletionParams, get_llm_provider

    user_prompt = (
        f"Task:\n{task_prompt}\n\n"
        f"Trial outcome: score={score:.4f}, status={status_line!r}\n\n"
        f"Trajectory summary (final response + last tool calls):\n{trace_summary}\n\n"
        "Reflection (max 100 words; concrete, actionable, no solution):"
    )
    params = ChatCompletionParams(
        model=model,
        messages=[
            {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        tools=None,
        max_tokens=max_tokens,
    )
    provider = get_llm_provider()
    resp = provider.chat_completions_create(params)
    text = (resp.message.content or "").strip()
    return text


def _run_one_task(
    *,
    benchmark: str,
    pool: str,
    ep: int,
    base_prompt: str,
    num_trials: int,
    memory_window: int,
    max_turns: int,
    success_threshold: float,
    reflection_model: str,
    reflection_max_tokens: int,
    skills_dir: str,
    cache_dir: str | None,
    cl_env: str,
    cl_train_size: int,
    cl_eval_size: int,
    seed: int,
) -> dict[str, Any]:
    """Trial loop for a single Reflexion episode (runs in worker process).

    Trials are sequential by design: each reflection depends on the prior
    rollout. The episode is written to disk via the shared per-prompt cache
    so a resumed run picks up at the next un-cached trial.
    """
    adapter = make_adapter(
        benchmark,
        cl_env=cl_env,
        cl_train_size=cl_train_size,
        cl_eval_size=cl_eval_size,
        seed=seed,
    )
    cache_dir_path = Path(cache_dir) if cache_dir else None
    skills_dir_path = Path(skills_dir)

    memory: list[str] = []
    trial_records: list[dict[str, Any]] = []
    best_score = -1.0
    best_trial = 0
    early_stopped = False
    task_key = adapter.task_key_for_episode(pool, ep)
    task_prompt_recorded = ""

    for trial in range(1, num_trials + 1):
        extra_prompt = build_extra_prompt(base_prompt, memory, memory_window)
        results = run_episodes_for_prompt(
            benchmark=benchmark,
            pool=pool,
            episode_indices=[ep],
            extra_prompt=extra_prompt,
            max_turns=max_turns,
            skills_dir=skills_dir_path,
            max_workers=1,
            cache_dir=cache_dir_path,
            cl_env=cl_env,
            cl_train_size=cl_train_size,
            cl_eval_size=cl_eval_size,
            seed=seed,
            adapter=adapter,
        )
        result = results[0]
        task_prompt_recorded = result.task_prompt
        trial_records.append({
            "trial": trial,
            "extra_prompt": extra_prompt,
            "score": result.score,
            "status_line": result.status_line,
            "evidence": result.evidence,
            "tool_call_count": result.tool_call_count,
            "trace_summary": result.trace_summary,
            "final_response": result.final_response,
            "memory_at_trial_start": list(memory),
        })

        if result.score > best_score:
            best_score = result.score
            best_trial = trial

        if result.score >= success_threshold:
            early_stopped = True
            break

        if trial < num_trials:
            try:
                reflection = call_reflection_llm(
                    task_prompt=result.task_prompt,
                    trace_summary=result.trace_summary,
                    score=result.score,
                    status_line=result.status_line,
                    model=reflection_model,
                    max_tokens=reflection_max_tokens,
                )
            except Exception as exc:
                reflection = ""
                trial_records[-1]["reflection_error"] = str(exc)[:240]
            memory.append(reflection)

    return {
        "episode_index": ep,
        "task_key": task_key,
        "task_prompt": task_prompt_recorded,
        "best_score": best_score,
        "best_trial": best_trial,
        "early_stopped": early_stopped,
        "num_trials_run": len(trial_records),
        "final_memory": memory,
        "trials": trial_records,
    }


def build_extra_prompt(base_prompt: str, memory: list[str], window: int) -> str:
    """Combine base default with last `window` non-empty reflections."""
    # Filter empties first; if nothing useful remains, return base unchanged
    # (avoids leaving a header followed by an empty bullet list).
    non_empty = [note.strip() for note in memory if note and note.strip()]
    recent = non_empty[-window:]
    if not recent:
        return base_prompt
    reflections_block = "\n".join(f"- {note}" for note in recent)
    return (
        f"{base_prompt}\n\n"
        f"Reflections from previous unsuccessful attempts (apply these now):\n"
        f"{reflections_block}"
    )


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def print_trial_line(prefix: str, ep: int, trial: int, result: EpisodeResult) -> None:
    print(
        f"{prefix} ep={ep} trial={trial} task={result.task_key} "
        f"score={result.score:.4f} tools={result.tool_call_count}"
    )


def resolve_eval_split(args: argparse.Namespace) -> tuple[str, int, int]:
    if args.pool is not None:
        resolved_pool = "eval" if args.pool == "full" else args.pool
        return resolved_pool, args.eval_episodes, 0

    validation_episodes = args.validation_episodes
    test_episodes = args.test_episodes

    if validation_episodes is None and test_episodes is None:
        if args.benchmark == "omni_math":
            validation_episodes = min(args.omni_validation_episodes, args.eval_episodes)
            test_episodes = max(args.eval_episodes - validation_episodes, 0)
        else:
            validation_episodes = args.eval_episodes
            test_episodes = 0
    else:
        validation_episodes = args.eval_episodes if validation_episodes is None else validation_episodes
        test_episodes = 0 if test_episodes is None else test_episodes

    validation_pool = "val" if test_episodes > 0 else "eval"
    return validation_pool, validation_episodes, test_episodes


def main() -> None:
    args = parse_args()

    run_name = args.run_name or f"{args.benchmark}_reflexion_{args.seed}"
    run_name = sanitize_name(run_name)
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    empty_skills_dir = run_dir / "empty_skills"
    empty_skills_dir.mkdir(parents=True, exist_ok=True)

    episodes_dir = run_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = args.cache_dir if args.cache_dir is not None else run_dir / "episode_cache"

    base_prompt = load_initial_prompt(args)
    (run_dir / "default_prompt.txt").write_text(base_prompt, encoding="utf-8")

    reflection_model = args.reflection_engine or os.getenv("MODEL_ID") or "gpt-4o"

    config = {
        "benchmark": args.benchmark,
        "pool": args.pool,
        "eval_episodes": args.eval_episodes,
        "num_trials": args.num_trials,
        "memory_window": args.memory_window,
        "max_turns": args.max_turns,
        "success_threshold": args.success_threshold,
        "reflection_engine": reflection_model,
        "seed": args.seed,
        "default_prompt": base_prompt,
        "task_max_workers": args.task_max_workers,
        "cache_dir": str(cache_dir),
    }
    print(f"Benchmark        : {args.benchmark}")
    print(f"Pool             : {args.pool}")
    print(f"Eval episodes    : {args.eval_episodes}")
    print(f"Trials per task  : {args.num_trials}")
    print(f"Memory window    : {args.memory_window}")
    print(f"Max turns        : {args.max_turns}")
    print(f"Task workers     : {args.task_max_workers}")
    print(f"Cache dir        : {cache_dir}")
    print(f"Reflection model : {reflection_model}")
    print(f"Run dir          : {run_dir}")
    print("")

    # Resume: skip episodes that already have a complete record on disk.
    episodes_records_by_ep: dict[int, dict[str, Any]] = {}
    todo_eps: list[int] = []
    for ep in range(1, args.eval_episodes + 1):
        ep_path = episodes_dir / f"episode_{ep:03d}.json"
        if ep_path.exists():
            try:
                rec = json.loads(ep_path.read_text(encoding="utf-8"))
                if "best_score" in rec and "trials" in rec:
                    episodes_records_by_ep[ep] = rec
                    continue
            except Exception:
                pass
        todo_eps.append(ep)

    if episodes_records_by_ep:
        print(
            f"Resume: {len(episodes_records_by_ep)} cached episode(s) found, "
            f"{len(todo_eps)} remaining."
        )

    def handle_episode_record(ep_record: dict[str, Any]) -> None:
        ep_idx = ep_record["episode_index"]
        episodes_records_by_ep[ep_idx] = ep_record
        ep_path = episodes_dir / f"episode_{ep_idx:03d}.json"
        ep_path.write_text(
            json.dumps(ep_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"  episode {ep_idx} done: best_trial={ep_record['best_trial']} "
            f"best_score={ep_record['best_score']:.4f} "
            f"early_stopped={ep_record['early_stopped']}"
        )
        # Snapshot results.json after every completion for resume-friendliness.
        ordered = [episodes_records_by_ep[i] for i in sorted(episodes_records_by_ep)]
        scores = [r["best_score"] for r in ordered]
        snapshot = {
            "config": config,
            "episodes": ordered,
            "summary": {
                "completed_episodes": len(ordered),
                "mean_best_score": mean(scores) if scores else 0.0,
            },
        }
        (run_dir / "results.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    worker_kwargs = dict(
        benchmark=args.benchmark,
        pool=args.pool,
        base_prompt=base_prompt,
        num_trials=args.num_trials,
        memory_window=args.memory_window,
        max_turns=args.max_turns,
        success_threshold=args.success_threshold,
        reflection_model=reflection_model,
        reflection_max_tokens=args.reflection_max_tokens,
        skills_dir=str(empty_skills_dir),
        cache_dir=str(cache_dir),
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )

    if todo_eps:
        if args.task_max_workers <= 1:
            for ep in todo_eps:
                ep_record = _run_one_task(ep=ep, **worker_kwargs)
                handle_episode_record(ep_record)
        else:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.task_max_workers, mp_context=ctx
            ) as executor:
                futures = {
                    executor.submit(_run_one_task, ep=ep, **worker_kwargs): ep
                    for ep in todo_eps
                }
                for fut in concurrent.futures.as_completed(futures):
                    ep_idx = futures[fut]
                    try:
                        ep_record = fut.result()
                    except Exception as exc:
                        print(
                            f"  episode {ep_idx} FAILED: {str(exc)[:200]}; "
                            "writing stub record."
                        )
                        ep_record = {
                            "episode_index": ep_idx,
                            "task_key": f"unknown_ep_{ep_idx}",
                            "task_prompt": "",
                            "best_score": 0.0,
                            "best_trial": 0,
                            "early_stopped": False,
                            "num_trials_run": 0,
                            "final_memory": [],
                            "trials": [],
                            "_error": str(exc)[:1000],
                        }
                    handle_episode_record(ep_record)

    final_records = [episodes_records_by_ep[i] for i in sorted(episodes_records_by_ep)]
    best_scores = [r["best_score"] for r in final_records]

    print("Finished.")
    if best_scores:
        print(f"Mean best score: {mean(best_scores):.4f} over {len(best_scores)} episodes")
    results = {
        "config": config,
        "episodes": final_records,
        "summary": {
            "pool": args.pool,
            "completed_episodes": len(final_records),
            "mean_best_score": mean(best_scores) if best_scores else 0.0,
        },
    }
    (run_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Results       : {run_dir / 'results.json'}")
    print(f"Per-episode   : {episodes_dir}/")


if __name__ == "__main__":
    main()
