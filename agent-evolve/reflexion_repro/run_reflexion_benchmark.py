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
import json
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

from reflexion_repro.benchmark_adapters import EpisodeResult, make_adapter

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
        choices=["omni_math", "terminal_bench", "swebench", "clwebbench"],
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
    parser.add_argument("--pool", choices=["val", "test", "full", "eval"], default=None,
                        help="Which held-out subset to evaluate on. 'full' = legacy behavior "
                             "(entire eval pool, equivalent to old 'eval'). 'val' / 'test' "
                             "use the adapter's deterministic 50/50 sub-split (val_seed=42).")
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

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    validation_pool, validation_episodes, test_episodes = resolve_eval_split(args)

    base_prompt = load_initial_prompt(args)
    (run_dir / "default_prompt.txt").write_text(base_prompt, encoding="utf-8")

    reflection_model = args.reflection_engine or os.getenv("MODEL_ID") or "gpt-4o"

    config = {
        "benchmark": args.benchmark,
        "pool": validation_pool,
        "eval_episodes": args.eval_episodes,
        "validation_episodes": validation_episodes,
        "test_episodes": test_episodes,
        "num_trials": args.num_trials,
        "memory_window": args.memory_window,
        "max_turns": args.max_turns,
        "success_threshold": args.success_threshold,
        "reflection_engine": reflection_model,
        "seed": args.seed,
        "default_prompt": base_prompt,
    }
    print(f"Benchmark        : {args.benchmark}")
    if test_episodes > 0:
        print(f"Validation/Test  : {validation_episodes}/{test_episodes}")
    else:
        print(f"Eval episodes    : {validation_episodes}")
    print(f"Trials per task  : {args.num_trials}")
    print(f"Memory window    : {args.memory_window}")
    print(f"Max turns        : {args.max_turns}")
    print(f"Reflection model : {reflection_model}")
    print(f"Run dir          : {run_dir}")
    print("")

    episodes_records: list[dict[str, Any]] = []
    best_scores: list[float] = []

    for ep in range(1, validation_episodes + 1):
        memory: list[str] = []
        trial_records: list[dict[str, Any]] = []
        best_score = -1.0
        best_trial = 0
        early_stopped = False
        task_key = adapter.task_key_for_episode(validation_pool, ep)
        task_prompt_recorded = ""

        for trial in range(1, args.num_trials + 1):
            extra_prompt = build_extra_prompt(base_prompt, memory, args.memory_window)
            result = adapter.run_episode(
                pool=validation_pool,
                episode_index=ep,
                extra_prompt=extra_prompt,
                max_turns=args.max_turns,
                skills_dir=empty_skills_dir,
            )
            print_trial_line("trial", ep, trial, result)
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

            if result.score >= args.success_threshold:
                early_stopped = True
                break

            if trial < args.num_trials:
                # Catch reflection LLM failures so one transient API hiccup doesn't
                # abort the whole benchmark. Empty reflection is filtered out by
                # build_extra_prompt on the next trial.
                try:
                    reflection = call_reflection_llm(
                        task_prompt=result.task_prompt,
                        trace_summary=result.trace_summary,
                        score=result.score,
                        status_line=result.status_line,
                        model=reflection_model,
                        max_tokens=args.reflection_max_tokens,
                    )
                except Exception as exc:
                    print(f"  reflection-{trial}: LLM call failed ({exc}); using empty reflection.")
                    reflection = ""
                memory.append(reflection)
                preview = reflection[:160] + ("..." if len(reflection) > 160 else "")
                print(f"  reflection-{trial}: {preview if reflection else '(empty)'}")

        episode_record = {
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
        episodes_records.append(episode_record)
        best_scores.append(best_score)

        ep_path = episodes_dir / f"episode_{ep:03d}.json"
        ep_path.write_text(
            json.dumps(episode_record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"  episode {ep} done: best_trial={best_trial} best_score={best_score:.4f} "
            f"early_stopped={early_stopped}\n"
        )

        # Snapshot results.json after each episode for resume-friendliness
        snapshot = {
            "config": config,
            "episodes": episodes_records,
            "summary": {
                "completed_episodes": ep,
                "mean_best_score": mean(best_scores) if best_scores else 0.0,
                "eval_pool": validation_pool,
            },
        }
        (run_dir / "results.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    test_records: list[dict[str, Any]] = []
    test_scores: list[float] = []
    if test_episodes > 0:
        print("")
        print(f"Running test split on {test_episodes} episode(s)")
        for ep in range(1, test_episodes + 1):
            memory = []
            trial_records = []
            best_score = -1.0
            best_trial = 0
            early_stopped = False
            task_key = adapter.task_key_for_episode("test", ep)
            task_prompt_recorded = ""

            for trial in range(1, args.num_trials + 1):
                extra_prompt = build_extra_prompt(base_prompt, memory, args.memory_window)
                result = adapter.run_episode(
                    pool="test",
                    episode_index=ep,
                    extra_prompt=extra_prompt,
                    max_turns=args.max_turns,
                    skills_dir=empty_skills_dir,
                )
                print_trial_line("test", ep, trial, result)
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

                if result.score >= args.success_threshold:
                    early_stopped = True
                    break

                if trial < args.num_trials:
                    try:
                        reflection = call_reflection_llm(
                            task_prompt=result.task_prompt,
                            trace_summary=result.trace_summary,
                            score=result.score,
                            status_line=result.status_line,
                            model=reflection_model,
                            max_tokens=args.reflection_max_tokens,
                        )
                    except Exception as exc:
                        print(f"  test-reflection-{trial}: LLM call failed ({exc}); using empty reflection.")
                        reflection = ""
                    memory.append(reflection)
                    preview = reflection[:160] + ("..." if len(reflection) > 160 else "")
                    print(f"  test-reflection-{trial}: {preview if reflection else '(empty)'}")

            episode_record = {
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
            test_records.append(episode_record)
            test_scores.append(best_score)
            print(
                f"  test episode {ep} done: best_trial={best_trial} best_score={best_score:.4f} "
                f"early_stopped={early_stopped}\n"
            )

    print("Finished.")
    if best_scores:
        if test_episodes > 0:
            print(f"Validation mean best score: {mean(best_scores):.4f} over {len(best_scores)} episodes")
        else:
            print(f"Mean best score: {mean(best_scores):.4f} over {len(best_scores)} episodes")
    if test_scores:
        print(f"Test mean best score: {mean(test_scores):.4f} over {len(test_scores)} episodes")
    summary = {
        "eval_pool": validation_pool,
        "mean_best_score": mean(best_scores) if best_scores else 0.0,
        "validation_mean_best_score": mean(best_scores) if best_scores else 0.0,
        "validation_episodes_completed": len(best_scores),
        "test_mean_best_score": mean(test_scores) if test_scores else None,
        "test_episodes_completed": len(test_scores),
    }
    results = {
        "config": config,
        "episodes": episodes_records,
        "test_episodes": test_records,
        "summary": summary,
    }
    (run_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Results       : {run_dir / 'results.json'}")
    print(f"Per-episode   : {episodes_dir}/")


if __name__ == "__main__":
    main()
