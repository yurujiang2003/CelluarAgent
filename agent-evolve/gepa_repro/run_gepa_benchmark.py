#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=True)

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[1]
GEPA_ROOT = REPO_ROOT / "gepa"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(AGENT_EVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_EVOLVE_ROOT))
if str(GEPA_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(GEPA_ROOT / "src"))

from gepa_repro.benchmark_adapters import BenchmarkExample, EpisodeResult, build_examples, make_adapter


DEFAULT_PROMPTS = {
    "omni_math": (
        "Read the problem exactly, reason carefully, and normalize the final mathematical expression "
        "before submitting. Prefer exact symbolic answers over verbose prose."
    ),
    "terminal_bench": (
        "Inspect quickly, localize the task requirements, and prefer the smallest reliable change. "
        "Use submit only after the task is genuinely ready."
    ),
    "swebench": (
        "Understand the issue before editing, make the narrowest patch that addresses the root cause, "
        "and use tests or direct evidence to validate the fix."
    ),
    "clwebbench": (
        "Follow the requested JSON schema strictly, avoid extra commentary, and make sure the final "
        "submitted state matches the environment's expected keys."
    ),
}

OBJECTIVES = {
    "omni_math": "Optimize an agent instruction so the agent solves more Omni-MATH problems correctly.",
    "terminal_bench": "Optimize an agent instruction so the agent completes more Terminal-Bench tasks successfully.",
    "swebench": "Optimize an agent instruction so the agent resolves more SWE-Bench issues with correct patches.",
    "clwebbench": "Optimize an agent instruction so the agent achieves higher CLWebBench rewards with valid JSON actions.",
}

BACKGROUNDS = {
    "omni_math": (
        "The agent interacts only through env_* tools. Good instructions improve mathematical verification, "
        "answer extraction, and final formatting discipline."
    ),
    "terminal_bench": (
        "The agent works inside a containerized terminal environment and is scored by tests. "
        "Good instructions improve task decomposition, cautious editing, and submit timing."
    ),
    "swebench": (
        "The agent edits a repository inside a Docker environment and is scored by the SWE-Bench harness. "
        "Good instructions improve debugging focus, patch minimality, and evidence-driven validation."
    ),
    "clwebbench": (
        "The agent reads a task description and must submit a JSON state/action. "
        "Good instructions improve schema compliance and reward-targeted decision making."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone GEPA-style prompt optimization for agent-evolve benchmarks.",
    )
    parser.add_argument("--benchmark", required=True, choices=["omni_math", "terminal_bench", "swebench", "clwebbench"])
    parser.add_argument("--reflection-lm", default="openai/gpt-5")
    parser.add_argument("--train-episodes", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--max-metric-calls", type=int, default=48)
    parser.add_argument("--reflection-minibatch-size", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--run-dir", type=Path, default=AGENT_EVOLVE_ROOT / "gepa_runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--initial-prompt-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clwebbench-env", default=os.getenv("CLWEBBENCH_ENV", "shopping"))
    parser.add_argument("--cl-train-size", type=int, default=50)
    parser.add_argument("--cl-eval-size", type=int, default=20)
    parser.add_argument("--skip-perfect-score", action="store_true")
    return parser.parse_args()


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def load_initial_prompt(args: argparse.Namespace) -> str:
    if args.initial_prompt_file is not None:
        return args.initial_prompt_file.read_text(encoding="utf-8").strip()
    return DEFAULT_PROMPTS[args.benchmark]


def result_to_side_info(result: EpisodeResult, prompt: str, example: BenchmarkExample) -> dict[str, Any]:
    return {
        "score": result.score,
        "Input": {
            "benchmark": result.benchmark,
            "pool": result.pool,
            "episode_index": result.episode_index,
            "task_key": result.task_key,
            "task_prompt": result.task_prompt,
        },
        "Output": {
            "final_response": result.final_response,
            "tool_call_count": result.tool_call_count,
            "status_line": result.status_line,
        },
        "Expected": {
            "optimization_target": f"higher {result.benchmark} benchmark score",
        },
        "Feedback": (
            f"Candidate instruction earned score={result.score:.4f} on task {result.task_key}. "
            f"Use the rollout evidence to understand what helped or hurt."
        ),
        "evidence": result.evidence,
        "trace_summary": result.trace_summary,
        "candidate_prompt": prompt,
        "example_meta": {
            "pool": example.pool,
            "episode_index": example.episode_index,
            "task_key": example.task_key,
        },
    }


def evaluate_candidate_on_examples(
    *,
    adapter: Any,
    prompt: str,
    examples: list[BenchmarkExample],
    max_turns: int,
    skills_dir: Path,
) -> list[EpisodeResult]:
    return [
        adapter.run_episode(
            pool=example.pool,
            episode_index=example.episode_index,
            extra_prompt=prompt,
            max_turns=max_turns,
            skills_dir=skills_dir,
        )
        for example in examples
    ]


def mean_score(results: list[EpisodeResult]) -> float:
    return mean([result.score for result in results]) if results else 0.0


def print_result(prefix: str, result: EpisodeResult) -> None:
    print(
        f"{prefix} ep={result.episode_index} pool={result.pool} task={result.task_key} "
        f"score={result.score:.4f} tools={result.tool_call_count}"
    )


def main() -> None:
    args = parse_args()
    try:
        import gepa.optimize_anything as oa
        from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything
    except Exception as exc:
        raise SystemExit(
            "Failed to import local GEPA dependencies. "
            "Install the missing packages for the local gepa checkout first. "
            f"Original error: {exc}"
        ) from exc

    run_name = sanitize_name(args.run_name or f"{args.benchmark}_gepa_{args.seed}")
    run_dir = args.run_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    empty_skills_dir = run_dir / "empty_skills"
    empty_skills_dir.mkdir(parents=True, exist_ok=True)

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )

    trainset = build_examples(adapter, "train", args.train_episodes)
    valset = build_examples(adapter, "eval", args.eval_episodes)
    initial_prompt = load_initial_prompt(args)

    print(f"Benchmark             : {args.benchmark}")
    print(f"Reflection LM         : {args.reflection_lm}")
    print(f"Run dir               : {run_dir}")
    print(f"Train/Eval episodes   : {args.train_episodes}/{args.eval_episodes}")
    print(f"Reflection minibatch  : {args.reflection_minibatch_size}")
    print(f"Max metric calls      : {args.max_metric_calls}")
    print("")

    def evaluator(candidate: str, example: BenchmarkExample) -> tuple[float, dict[str, Any]]:
        result = adapter.run_episode(
            pool=example.pool,
            episode_index=example.episode_index,
            extra_prompt=candidate,
            max_turns=args.max_turns,
            skills_dir=empty_skills_dir,
        )
        oa.log(result.trace_summary)
        return result.score, result_to_side_info(result, candidate, example)

    baseline_eval = evaluate_candidate_on_examples(
        adapter=adapter,
        prompt=initial_prompt,
        examples=valset,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
    )
    baseline_eval_mean = mean_score(baseline_eval)
    for result in baseline_eval:
        print_result("baseline", result)
    print(f"Baseline eval mean    : {baseline_eval_mean:.4f}")
    print("")

    # Guard against parallel evaluation on SWE-Bench: SWEBenchEnvironment is
    # a process-level singleton (the registry caches one instance per task
    # name) and shares a single Docker session/container plus the
    # _LAST_SUBMISSIONS / _eval_cache module dicts. Concurrent evaluators
    # would clobber each other's containers and cross-contaminate patches.
    effective_workers = args.max_workers
    if args.benchmark == "swebench" and effective_workers > 1:
        print(
            f"WARNING: --max-workers={args.max_workers} is unsafe with "
            "swebench (singleton Docker session per process); forcing "
            "max_workers=1 for this run."
        )
        effective_workers = 1
    use_parallel = effective_workers > 1

    gepa_config = GEPAConfig(
        engine=EngineConfig(
            run_dir=str(run_dir),
            max_metric_calls=args.max_metric_calls,
            parallel=use_parallel,
            max_workers=effective_workers,
            cache_evaluation=True,
            track_best_outputs=True,
            seed=args.seed,
        ),
        reflection=ReflectionConfig(
            reflection_lm=args.reflection_lm,
            reflection_minibatch_size=args.reflection_minibatch_size,
            skip_perfect_score=args.skip_perfect_score,
        ),
    )

    result = optimize_anything(
        seed_candidate=initial_prompt,
        evaluator=evaluator,
        dataset=trainset,
        valset=valset,
        objective=OBJECTIVES[args.benchmark],
        background=BACKGROUNDS[args.benchmark],
        config=gepa_config,
    )

    best_prompt = result.best_candidate
    optimized_eval = evaluate_candidate_on_examples(
        adapter=adapter,
        prompt=best_prompt,
        examples=valset,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
    )
    optimized_eval_mean = mean_score(optimized_eval)
    for result_item in optimized_eval:
        print_result("optimized", result_item)
    print(f"Optimized eval mean   : {optimized_eval_mean:.4f}")
    print(f"Improvement           : {optimized_eval_mean - baseline_eval_mean:.4f}")

    summary = {
        "benchmark": args.benchmark,
        "reflection_lm": args.reflection_lm,
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "max_metric_calls": args.max_metric_calls,
        "reflection_minibatch_size": args.reflection_minibatch_size,
        "baseline_prompt": initial_prompt,
        "best_prompt": best_prompt,
        "baseline_eval_mean": baseline_eval_mean,
        "optimized_eval_mean": optimized_eval_mean,
        "improvement": optimized_eval_mean - baseline_eval_mean,
        "baseline_eval": [
            {
                "episode_index": item.episode_index,
                "pool": item.pool,
                "task_key": item.task_key,
                "score": item.score,
                "status_line": item.status_line,
                "tool_call_count": item.tool_call_count,
            }
            for item in baseline_eval
        ],
        "optimized_eval": [
            {
                "episode_index": item.episode_index,
                "pool": item.pool,
                "task_key": item.task_key,
                "score": item.score,
                "status_line": item.status_line,
                "tool_call_count": item.tool_call_count,
            }
            for item in optimized_eval
        ],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "baseline_prompt.txt").write_text(initial_prompt, encoding="utf-8")
    (run_dir / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")

    print("")
    print(f"Best prompt           : {run_dir / 'best_prompt.txt'}")
    print(f"Summary               : {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
