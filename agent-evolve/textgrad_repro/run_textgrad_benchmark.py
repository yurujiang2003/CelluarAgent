#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TEXTGRAD_ROOT = REPO_ROOT / "textgrad"
if str(TEXTGRAD_ROOT) not in sys.path:
    sys.path.insert(0, str(TEXTGRAD_ROOT))
if str(AGENT_EVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_EVOLVE_ROOT))

from textgrad_repro.benchmark_adapters import (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone TextGrad-style prompt optimization for agent-evolve benchmarks.",
    )
    parser.add_argument("--benchmark", required=True, choices=["omni_math", "terminal_bench", "swebench", "clwebbench", "ifbench", "ifeval", "alpaca_eval", "alpaca_eval_2"])
    parser.add_argument("--backward-engine", default="experimental:gpt-4o")
    parser.add_argument("--train-episodes", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--validation-episodes", type=int, default=None)
    parser.add_argument("--test-episodes", type=int, default=None)
    parser.add_argument("--omni-validation-episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--gradient-memory", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=AGENT_EVOLVE_ROOT / "textgrad_runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--initial-prompt-file", type=Path, default=None)
    parser.add_argument("--validation-revert", action="store_true")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-max-workers", type=int, default=1)
    parser.add_argument(
        "--train-max-workers", type=int, default=1,
        help="Run the train rollouts within one optimizer step in parallel "
             "via ProcessPoolExecutor (each worker spawns its own adapter / "
             "Docker container). Default 1 (sequential, identical to legacy). "
             "Increase only for SWE-Bench; gradients are still collected "
             "across the batch before the optimizer step.",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Per-(pool, episode, prompt+max_turns) JSON cache directory. "
             "Defaults to <run_dir>/episode_cache so re-running the script "
             "skips already-completed rollouts (resume).",
    )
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


def make_loss_module(tg: Any, multi_field_evaluation_cls: Any, engine_name: Any) -> Any:
    instruction = (
        "You are critiquing additional system instructions for an agent. "
        "Use the benchmark task prompt, benchmark outcome, and rollout summary as evidence. "
        "Explain how the system instructions should change to improve future benchmark score. "
        "Focus on concrete strategy flaws, missing checks, or counterproductive guidance. "
        "Do not rewrite the whole prompt; provide concise but actionable criticism."
    )
    return multi_field_evaluation_cls(
        evaluation_instruction=tg.Variable(
            instruction,
            requires_grad=False,
            role_description="instruction for critiquing an agent prompt",
        ),
        role_descriptions=[
            "system instructions being optimized",
            "benchmark task prompt",
            "benchmark outcome",
            "rollout summary",
        ],
        engine=engine_name,
    )


def resolve_backward_engine(engine_spec: str) -> Any:
    if engine_spec == "openrouter-direct":
        from textgrad_repro.openrouter_engine import OpenRouterDirectEngine

        model = os.getenv("TEXTGRAD_OPENROUTER_MODEL", "openai/gpt-4o-mini")
        temperature_raw = os.getenv("TEXTGRAD_OPENROUTER_TEMPERATURE", "").strip()
        max_tokens_raw = os.getenv("TEXTGRAD_OPENROUTER_MAX_TOKENS", "").strip()
        top_p_raw = os.getenv("TEXTGRAD_OPENROUTER_TOP_P", "").strip()
        return OpenRouterDirectEngine(
            model,
            temperature=float(temperature_raw) if temperature_raw else None,
            max_tokens=int(max_tokens_raw) if max_tokens_raw else 2000,
            top_p=float(top_p_raw) if top_p_raw else None,
        )
    if engine_spec.startswith("openrouter-direct:"):
        from textgrad_repro.openrouter_engine import OpenRouterDirectEngine

        model = engine_spec.split(":", 1)[1].strip()
        if not model:
            raise ValueError("openrouter-direct:MODEL requires a non-empty model name.")
        temperature_raw = os.getenv("TEXTGRAD_OPENROUTER_TEMPERATURE", "").strip()
        max_tokens_raw = os.getenv("TEXTGRAD_OPENROUTER_MAX_TOKENS", "").strip()
        top_p_raw = os.getenv("TEXTGRAD_OPENROUTER_TOP_P", "").strip()
        return OpenRouterDirectEngine(
            model,
            temperature=float(temperature_raw) if temperature_raw else None,
            max_tokens=int(max_tokens_raw) if max_tokens_raw else 2000,
            top_p=float(top_p_raw) if top_p_raw else None,
        )
    return engine_spec


def score_average(episodes: list[EpisodeResult]) -> float:
    return mean([episode.score for episode in episodes]) if episodes else 0.0


def metric_average(episodes: list[EpisodeResult], key: str) -> float | None:
    values = [
        float(episode.metrics[key])
        for episode in episodes
        if episode.metrics.get(key) is not None
    ]
    return mean(values) if values else None


def resolve_eval_split(args: argparse.Namespace) -> tuple[str, int, int]:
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


def evaluate_prompt(
    *,
    benchmark: str,
    adapter: Any,
    prompt_text: str,
    pool: str,
    episodes: int,
    start_episode: int,
    max_turns: int,
    skills_dir: Path,
    cl_env: str,
    cl_train_size: int,
    cl_eval_size: int,
    seed: int,
    max_workers: int = 1,
    cache_dir: Path | None = None,
) -> list[EpisodeResult]:
    """Thin wrapper over the shared parallel helper.

    Uses ProcessPoolExecutor when ``max_workers > 1`` (SWE-Bench safe because
    each worker creates its own adapter / Docker session) and reads/writes a
    per-(pool, ep, prompt) cache when ``cache_dir`` is provided.
    """
    return run_episodes_for_prompt(
        benchmark=benchmark,
        pool=pool,
        episode_indices=list(range(start_episode, start_episode + episodes)),
        extra_prompt=prompt_text,
        max_turns=max_turns,
        skills_dir=skills_dir,
        max_workers=max_workers,
        cache_dir=cache_dir,
        cl_env=cl_env,
        cl_train_size=cl_train_size,
        cl_eval_size=cl_eval_size,
        seed=seed,
        adapter=adapter,
    )


def outcome_text(result: EpisodeResult) -> str:
    return (
        f"score={result.score:.4f}\n"
        f"status={result.status_line}\n"
        f"evidence={json.dumps(result.evidence, ensure_ascii=False)}"
    )


def print_episode_line(prefix: str, result: EpisodeResult) -> None:
    print(
        f"{prefix} ep={result.episode_index} task={result.task_key} "
        f"score={result.score:.4f} tools={result.tool_call_count}",
        flush=True,
    )
    if result.status_line:
        print(f"  status: {result.status_line}", flush=True)


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def log_line(message: str = "") -> None:
    print(message, flush=True)


def prompt_preview(text: str, *, limit: int = 220) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def serialize_results(items: list[EpisodeResult]) -> list[dict[str, Any]]:
    return [
        {
            "episode_index": item.episode_index,
            "task_key": item.task_key,
            "score": item.score,
            "status_line": item.status_line,
            "tool_call_count": item.tool_call_count,
            "trace_summary": item.trace_summary,
            "metrics": item.metrics,
        }
        for item in items
    ]


def main() -> None:
    args = parse_args()
    try:
        import textgrad as tg
        from textgrad.loss import MultiFieldEvaluation
    except Exception as exc:
        raise SystemExit(
            "Failed to import local textgrad dependencies. "
            "Install the missing packages for the local textgrad checkout first, "
            "for example from its requirements/setup metadata. "
            f"Original error: {exc}"
        ) from exc

    run_name = args.run_name or f"{args.benchmark}_textgrad_{args.seed}"
    run_name = sanitize_name(run_name)
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    empty_skills_dir = run_dir / "empty_skills"
    empty_skills_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = args.cache_dir if args.cache_dir is not None else run_dir / "episode_cache"

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    validation_pool, val_episodes, test_episodes = resolve_eval_split(args)

    backward_engine = resolve_backward_engine(args.backward_engine)
    tg.set_backward_engine(backward_engine, override=True)
    loss_module = make_loss_module(tg, MultiFieldEvaluation, backward_engine)

    prompt_var = tg.Variable(
        load_initial_prompt(args),
        requires_grad=True,
        role_description=(
            f"additional system instructions for an agent solving {args.benchmark} tasks"
        ),
    )
    optimizer = tg.TGD(
        parameters=[prompt_var],
        engine=backward_engine,
        gradient_memory=args.gradient_memory,
        constraints=[
            "Keep the instructions under 220 words.",
            "Do not contradict the benchmark task rules.",
            "Do not tell the agent to use tools that are unavailable.",
            "Preserve the benchmark's required output format.",
        ],
    )

    results: dict[str, Any] = {
        "benchmark": args.benchmark,
        "backward_engine": args.backward_engine,
        "resolved_backward_engine": getattr(backward_engine, "model_string", args.backward_engine),
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "max_turns": args.max_turns,
        "validation_revert": args.validation_revert,
        "steps": [],
        "initial_prompt": prompt_var.value,
    }
    status_path = run_dir / "status.json"
    run_started_at = time.time()

    log_line(f"Benchmark      : {args.benchmark}")
    log_line(f"Backward engine: {args.backward_engine}")
    log_line(f"Run dir        : {run_dir}")
    log_line(f"Train episodes : {args.train_episodes}")
    if test_episodes > 0:
        log_line(f"Validation/Test: {val_episodes}/{test_episodes}")
    else:
        log_line(f"Eval episodes  : {args.eval_episodes}")
    log_line(f"Batch size     : {args.batch_size}")
    log_line(f"Train workers  : {args.train_max_workers}")
    log_line(f"Eval workers   : {args.eval_max_workers}")
    log_line(f"Cache dir      : {cache_dir}")
    log_line(f"Max steps      : {args.max_steps}")
    log_line(f"Initial prompt : {prompt_preview(prompt_var.value)}")
    log_line("")

    best_prompt = prompt_var.value
    best_eval_score = -math.inf
    write_json(
        status_path,
        {
            "phase": "initial_eval",
            "step": 0,
            "best_eval_mean": None,
            "current_prompt_preview": prompt_preview(prompt_var.value),
            "run_dir": str(run_dir),
        },
    )

    initial_eval = evaluate_prompt(
        benchmark=args.benchmark,
        adapter=adapter,
        prompt_text=prompt_var.value,
        pool=validation_pool,
        episodes=val_episodes,
        start_episode=1,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
        max_workers=args.eval_max_workers,
        cache_dir=cache_dir,
    )
    for result in initial_eval:
        print_episode_line("eval:init", result)
    best_eval_score = score_average(initial_eval)
    results["initial_eval_mean"] = best_eval_score
    initial_eval_fractional_mean = metric_average(initial_eval, "fractional_reward")
    if initial_eval_fractional_mean is not None:
        results["initial_eval_fractional_mean"] = initial_eval_fractional_mean
    write_json(
        status_path,
        {
            "phase": "ready_to_train",
            "step": 0,
            "best_eval_mean": best_eval_score,
            "current_prompt_preview": prompt_preview(prompt_var.value),
            "run_dir": str(run_dir),
        },
    )
    if test_episodes > 0:
        log_line(f"Initial validation mean: {best_eval_score:.4f}")
    else:
        log_line(f"Initial eval mean: {best_eval_score:.4f}")
    if initial_eval_fractional_mean is not None:
        if test_episodes > 0:
            log_line(f"Initial validation fractional mean: {initial_eval_fractional_mean:.4f}")
        else:
            log_line(f"Initial eval fractional mean: {initial_eval_fractional_mean:.4f}")
    log_line("")

    for step in range(1, args.max_steps + 1):
        step_started_at = time.time()
        batch_start = (step - 1) * args.batch_size + 1
        batch_end = min(batch_start + args.batch_size - 1, args.train_episodes)
        if batch_start > args.train_episodes:
            break

        optimizer.zero_grad()
        batch_results: list[EpisodeResult] = []
        losses = []

        write_json(
            status_path,
            {
                "phase": "train_rollouts",
                "step": step,
                "train_episode_range": [batch_start, batch_end],
                "best_eval_mean": best_eval_score,
                "current_prompt_preview": prompt_preview(prompt_var.value),
                "run_dir": str(run_dir),
            },
        )
        log_line(
            f"Step {step}/{args.max_steps} train episodes {batch_start}-{batch_end} "
            f"(workers={args.train_max_workers})"
        )

        # Rollouts run in parallel (SWE-Bench safe: each worker owns its
        # adapter / Docker session). Loss accumulation stays sequential.
        train_results = evaluate_prompt(
            benchmark=args.benchmark,
            adapter=adapter,
            prompt_text=prompt_var.value,
            pool="train",
            episodes=batch_end - batch_start + 1,
            start_episode=batch_start,
            max_turns=args.max_turns,
            skills_dir=empty_skills_dir,
            cl_env=args.clwebbench_env,
            cl_train_size=args.cl_train_size,
            cl_eval_size=args.cl_eval_size,
            seed=args.seed,
            max_workers=args.train_max_workers,
            cache_dir=cache_dir,
        )
        for result in train_results:
            batch_results.append(result)
            print_episode_line("train", result)
            log_line(f"  gradient:start ep={result.episode_index}")
            loss = loss_module(
                [
                    prompt_var,
                    tg.Variable(
                        result.task_prompt,
                        requires_grad=False,
                        role_description="benchmark task prompt",
                    ),
                    tg.Variable(
                        outcome_text(result),
                        requires_grad=False,
                        role_description="benchmark outcome",
                    ),
                    tg.Variable(
                        result.trace_summary,
                        requires_grad=False,
                        role_description="rollout summary",
                    ),
                ]
            )
            losses.append(loss)
            log_line(f"  gradient:done ep={result.episode_index}")

        write_json(
            status_path,
            {
                "phase": "optimizer_step",
                "step": step,
                "train_episode_range": [batch_start, batch_end],
                "best_eval_mean": best_eval_score,
                "current_prompt_preview": prompt_preview(prompt_var.value),
                "run_dir": str(run_dir),
            },
        )
        log_line(f"Step {step}: backward on {len(losses)} loss(es)")
        total_loss = tg.sum(losses)
        total_loss.backward()
        log_line(f"Step {step}: optimizer update")
        optimizer.step()

        step_record: dict[str, Any] = {
            "step": step,
            "train_mean": score_average(batch_results),
            "prompt_after_step": prompt_var.value,
            "train_episodes": [
                {
                    "episode_index": result.episode_index,
                    "task_key": result.task_key,
                    "score": result.score,
                    "status_line": result.status_line,
                    "tool_call_count": result.tool_call_count,
                    "trace_summary": result.trace_summary,
                    "metrics": result.metrics,
                }
                for result in batch_results
            ],
        }

        log_line(f"Step {step} train mean: {step_record['train_mean']:.4f}")
        log_line(f"Updated prompt after step {step}:")
        log_line(prompt_var.value)
        log_line("")

        if step % args.eval_every == 0:
            write_json(
                status_path,
                {
                    "phase": "eval_rollouts",
                    "step": step,
                    "best_eval_mean": best_eval_score,
                    "current_prompt_preview": prompt_preview(prompt_var.value),
                    "run_dir": str(run_dir),
                },
            )
            if test_episodes > 0:
                log_line(f"Step {step}: starting validation on {val_episodes} episode(s)")
            else:
                log_line(f"Step {step}: starting eval on {args.eval_episodes} episode(s)")
            eval_results = evaluate_prompt(
                benchmark=args.benchmark,
                adapter=adapter,
                prompt_text=prompt_var.value,
                pool=validation_pool,
                episodes=val_episodes,
                start_episode=1,
                max_turns=args.max_turns,
                skills_dir=empty_skills_dir,
                cl_env=args.clwebbench_env,
                cl_train_size=args.cl_train_size,
                cl_eval_size=args.cl_eval_size,
                seed=args.seed,
                max_workers=args.eval_max_workers,
                cache_dir=cache_dir,
            )
            eval_mean = score_average(eval_results)
            eval_fractional_mean = metric_average(eval_results, "fractional_reward")
            step_record["eval_mean"] = eval_mean
            if eval_fractional_mean is not None:
                step_record["eval_fractional_mean"] = eval_fractional_mean
            step_record["eval_episodes"] = [
                {
                    "episode_index": result.episode_index,
                    "task_key": result.task_key,
                    "score": result.score,
                    "status_line": result.status_line,
                    "tool_call_count": result.tool_call_count,
                    "trace_summary": result.trace_summary,
                    "metrics": result.metrics,
                }
                for result in eval_results
            ]
            for result in eval_results:
                print_episode_line("eval", result)
            if test_episodes > 0:
                log_line(f"Validation mean after step {step}: {eval_mean:.4f}")
            else:
                log_line(f"Eval mean after step {step}: {eval_mean:.4f}")
            if eval_fractional_mean is not None:
                if test_episodes > 0:
                    log_line(f"Validation fractional mean after step {step}: {eval_fractional_mean:.4f}")
                else:
                    log_line(f"Eval fractional mean after step {step}: {eval_fractional_mean:.4f}")

            if eval_mean > best_eval_score:
                best_eval_score = eval_mean
                best_prompt = prompt_var.value
                log_line("New best prompt accepted.\n")
            elif args.validation_revert:
                prompt_var.set_value(best_prompt)
                step_record["reverted_to_best_prompt"] = True
                log_line("Eval dropped; reverted to previous best prompt.\n")
            else:
                log_line("Eval did not improve; keeping prompt anyway.\n")

        step_record["duration_sec"] = round(time.time() - step_started_at, 3)
        step_record["best_eval_mean_so_far"] = best_eval_score

        results["steps"].append(step_record)
        write_json(
            status_path,
            {
                "phase": "step_complete",
                "step": step,
                "step_duration_sec": step_record["duration_sec"],
                "best_eval_mean": best_eval_score,
                "current_prompt_preview": prompt_preview(prompt_var.value),
                "run_dir": str(run_dir),
            },
        )
        write_json(
            run_dir / "results.json",
            results,
        )
        (run_dir / "current_prompt.txt").write_text(prompt_var.value, encoding="utf-8")
        log_line(
            f"Step {step} complete in {step_record['duration_sec']:.1f}s | "
            f"best eval={best_eval_score:.4f}"
        )
        log_line("")

    results["best_prompt"] = best_prompt
    results["best_eval_mean"] = best_eval_score

    top_candidates: list[tuple[str, str, float]] = [
        ("baseline", results["initial_prompt"], results["initial_eval_mean"]),
        ("optimized", best_prompt, best_eval_score),
    ]
    best_validation_mean = max(score for _, _, score in top_candidates)
    selected_candidates = [
        (label, prompt, score)
        for label, prompt, score in top_candidates
        if score == best_validation_mean
    ]

    test_runs: dict[str, Any] = {}
    if test_episodes > 0:
        log_line("")
        log_line(
            f"Running test split on {test_episodes} episode(s) "
            f"for validation winner(s): {', '.join(label for label, _, _ in selected_candidates)}"
        )
        for label, prompt_text, validation_score in selected_candidates:
            test_results = evaluate_prompt(
                benchmark=args.benchmark,
                adapter=adapter,
                prompt_text=prompt_text,
                pool="test",
                episodes=test_episodes,
                start_episode=1,
                max_turns=args.max_turns,
                skills_dir=empty_skills_dir,
                cl_env=args.clwebbench_env,
                cl_train_size=args.cl_train_size,
                cl_eval_size=args.cl_eval_size,
                seed=args.seed,
                max_workers=args.eval_max_workers,
                cache_dir=cache_dir,
            )
            test_mean = score_average(test_results)
            test_fractional_mean = metric_average(test_results, "fractional_reward")
            for result in test_results:
                print_episode_line(f"{label}:test", result)
            log_line(f"{label.capitalize()} test mean     : {test_mean:.4f}")
            if test_fractional_mean is not None:
                log_line(f"{label.capitalize()} test fractional mean: {test_fractional_mean:.4f}")
            test_runs[label] = {
                "validation_mean": validation_score,
                "test_mean": test_mean,
                "test_fractional_mean": test_fractional_mean,
                "test_results": serialize_results(test_results),
            }

    (run_dir / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")
    results["total_duration_sec"] = round(time.time() - run_started_at, 3)
    if test_episodes > 0:
        results.update(
            {
                "validation_episodes": val_episodes,
                "test_episodes": test_episodes,
                "baseline_validation_mean": results["initial_eval_mean"],
                "optimized_validation_mean": best_eval_score,
                "best_validation_mean": best_validation_mean,
                "selected_for_test": [label for label, _, _ in selected_candidates],
                "test_runs": test_runs,
            }
        )
    write_json(
        status_path,
        {
            "phase": "finished",
            "step": len(results["steps"]),
            "best_eval_mean": best_eval_score,
            "current_prompt_preview": prompt_preview(best_prompt),
            "total_duration_sec": results["total_duration_sec"],
            "run_dir": str(run_dir),
        },
    )
    write_json(
        run_dir / "results.json",
        results,
    )

    log_line("Finished.")
    log_line(f"Best eval mean: {best_eval_score:.4f}")
    log_line(f"Best prompt   : {run_dir / 'best_prompt.txt'}")
    log_line(f"Results       : {run_dir / 'results.json'}")
    log_line(f"Status        : {status_path}")


if __name__ == "__main__":
    main()
