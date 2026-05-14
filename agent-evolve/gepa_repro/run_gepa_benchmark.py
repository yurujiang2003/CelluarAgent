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

load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[1]
GEPA_ROOT = REPO_ROOT / "gepa"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(AGENT_EVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_EVOLVE_ROOT))
if str(GEPA_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(GEPA_ROOT / "src"))

from gepa_repro.benchmark_adapters import (
    BenchmarkExample,
    EpisodeResult,
    build_examples,
    make_adapter,
    run_episodes_for_prompt,
)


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
    "ifbench": (
        "Read every constraint in the prompt's instruction list before composing, satisfy each one "
        "literally (the verifier is deterministic Python — exact word counts, keyword presence, "
        "character-level format), and submit ONLY the answer text via env_step(answer=...) with no "
        "preamble, code fences, or markdown decoration."
    ),
}

OBJECTIVES = {
    "omni_math": "Optimize an agent instruction so the agent solves more Omni-MATH problems correctly.",
    "terminal_bench": "Optimize an agent instruction so the agent completes more Terminal-Bench tasks successfully.",
    "swebench": "Optimize an agent instruction so the agent resolves more SWE-Bench issues with correct patches.",
    "clwebbench": "Optimize an agent instruction so the agent achieves higher CLWebBench rewards with valid JSON actions.",
    "ifbench": "Optimize an agent instruction so the agent satisfies more per-constraint IFBench checks (prompt-level loose accuracy).",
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
    "ifbench": (
        "Each IFBench item is a single-turn instruction-following task: the prompt lists multiple "
        "constraints (word counts, keyword presence, formatting rules) verified deterministically by "
        "Python. The agent submits ONE response via env_step(answer=...) — only that string is graded; "
        "any extra preamble or markdown breaks character-level constraints. Good instructions improve "
        "per-constraint compliance and discourage decorative output."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone GEPA-style prompt optimization for agent-evolve benchmarks.",
    )
    parser.add_argument("--benchmark", required=True, choices=["omni_math", "terminal_bench", "swebench", "clwebbench", "ifbench", "ifeval", "alpaca_eval", "alpaca_eval_2"])
    parser.add_argument("--reflection-lm", default="openrouter-direct")
    parser.add_argument("--train-episodes", type=int, default=8)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--validation-episodes", type=int, default=None)
    parser.add_argument("--test-episodes", type=int, default=None)
    parser.add_argument("--omni-validation-episodes", type=int, default=10)
    parser.add_argument("--max-metric-calls", type=int, default=48)
    parser.add_argument("--reflection-minibatch-size", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=8,
                        help="Workers for the GEPA optimizer's internal metric loop. "
                             "Forced to 1 for SWE-Bench (the GEPA library uses an "
                             "in-process executor that cannot share a SWEBenchEnvironment).")
    parser.add_argument(
        "--external-eval-max-workers", type=int, default=1,
        help="Workers used outside GEPA's core, for the wrapper's "
             "baseline_eval / optimized_eval / test_runs evaluations of a "
             "single candidate prompt across many episodes. Default 1; "
             "increase to parallelise SWE-Bench (each worker spawns its own "
             "Docker session, so this is safe).",
    )
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--run-dir", type=Path, default=AGENT_EVOLVE_ROOT / "gepa_runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--initial-prompt-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clwebbench-env", default=os.getenv("CLWEBBENCH_ENV", "corpdesk"))
    parser.add_argument("--cl-train-size", type=int, default=50)
    parser.add_argument("--cl-eval-size", type=int, default=20)
    parser.add_argument("--skip-perfect-score", action="store_true")
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Per-(pool, episode, prompt+max_turns) JSON cache directory. "
             "Used by the wrapper's external evaluations (baseline / optimized / "
             "test). Defaults to <run_dir>/episode_cache so re-running the script "
             "skips already-completed wrapper-level rollouts (resume).",
    )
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
    benchmark: str,
    adapter: Any,
    prompt: str,
    examples: list[BenchmarkExample],
    max_turns: int,
    skills_dir: Path,
    max_workers: int = 1,
    cache_dir: Path | None = None,
    cl_env: str = "shopping",
    cl_train_size: int = 50,
    cl_eval_size: int = 20,
    seed: int = 42,
) -> list[EpisodeResult]:
    """Evaluate a single candidate prompt across a list of benchmark examples.

    All examples in the list share a single prompt; episodes are independent
    so a process pool can dispatch them in parallel. We group by ``pool`` so
    each batch goes through the cache + parallel helper for one pool at a
    time (different pools have different env overrides).
    """
    if not examples:
        return []
    by_pool: dict[str, list[BenchmarkExample]] = {}
    order: dict[tuple[str, int], int] = {}
    for idx, ex in enumerate(examples):
        order[(ex.pool, ex.episode_index)] = idx
        by_pool.setdefault(ex.pool, []).append(ex)

    out: list[EpisodeResult | None] = [None] * len(examples)
    for pool, group in by_pool.items():
        results = run_episodes_for_prompt(
            benchmark=benchmark,
            pool=pool,
            episode_indices=[ex.episode_index for ex in group],
            extra_prompt=prompt,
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
        for r in results:
            out[order[(r.pool, r.episode_index)]] = r
    # All slots should be filled at this point.
    return [r for r in out if r is not None]


def mean_score(results: list[EpisodeResult]) -> float:
    return mean([result.score for result in results]) if results else 0.0


def print_result(prefix: str, result: EpisodeResult) -> None:
    print(
        f"{prefix} ep={result.episode_index} pool={result.pool} task={result.task_key} "
        f"score={result.score:.4f} tools={result.tool_call_count}"
    )


def serialize_results(items: list[EpisodeResult]) -> list[dict[str, Any]]:
    return [
        {
            "episode_index": item.episode_index,
            "pool": item.pool,
            "task_key": item.task_key,
            "score": item.score,
            "status_line": item.status_line,
            "tool_call_count": item.tool_call_count,
        }
        for item in items
    ]


def resolve_reflection_lm(spec: str) -> Any:
    if spec == "openrouter-direct":
        from gepa_repro.openrouter_lm import OpenRouterDirectLM

        model = os.getenv("GEPA_OPENROUTER_MODEL", "deepseek/deepseek-v3.2")
        temperature_raw = os.getenv("GEPA_OPENROUTER_TEMPERATURE", "").strip()
        max_tokens_raw = os.getenv("GEPA_OPENROUTER_MAX_TOKENS", "").strip()
        return OpenRouterDirectLM(
            model,
            temperature=float(temperature_raw) if temperature_raw else None,
            max_tokens=int(max_tokens_raw) if max_tokens_raw else 2000,
        )
    if spec.startswith("openrouter-direct:"):
        from gepa_repro.openrouter_lm import OpenRouterDirectLM

        model = spec.split(":", 1)[1].strip()
        if not model:
            raise ValueError("openrouter-direct:MODEL requires a non-empty model name.")
        temperature_raw = os.getenv("GEPA_OPENROUTER_TEMPERATURE", "").strip()
        max_tokens_raw = os.getenv("GEPA_OPENROUTER_MAX_TOKENS", "").strip()
        return OpenRouterDirectLM(
            model,
            temperature=float(temperature_raw) if temperature_raw else None,
            max_tokens=int(max_tokens_raw) if max_tokens_raw else 2000,
        )
    return spec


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

    cache_dir = args.cache_dir if args.cache_dir is not None else run_dir / "episode_cache"

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    reflection_lm = resolve_reflection_lm(args.reflection_lm)

    trainset = build_examples(adapter, "train", args.train_episodes)
    validation_pool, validation_episodes, test_episodes = resolve_eval_split(args)
    valset = build_examples(adapter, validation_pool, validation_episodes)
    testset = build_examples(adapter, "test", test_episodes) if test_episodes > 0 else []
    initial_prompt = load_initial_prompt(args)

    print(f"Benchmark             : {args.benchmark}")
    print(f"Reflection LM         : {args.reflection_lm}")
    print(f"Run dir               : {run_dir}")
    print(f"Train episodes        : {args.train_episodes}")
    if test_episodes > 0:
        print(f"Validation/Test split : {len(valset)}/{len(testset)}")
    else:
        print(f"Eval episodes         : {args.eval_episodes}")
    print(f"Reflection minibatch  : {args.reflection_minibatch_size}")
    print(f"Max metric calls      : {args.max_metric_calls}")
    print(f"External eval workers : {args.external_eval_max_workers}")
    print(f"Cache dir             : {cache_dir}")
    print("")

    def evaluator(candidate: str, example: BenchmarkExample) -> tuple[float, dict[str, Any]]:
        # GEPA's internal metric loop calls this for each (candidate, example).
        # We must use the in-process adapter (cannot fork inside the GEPA
        # callback loop because GEPA already controls its own concurrency).
        # The cache is consulted so a resumed run skips already-scored
        # (candidate, example) pairs created in earlier runs.
        results = run_episodes_for_prompt(
            benchmark=args.benchmark,
            pool=example.pool,
            episode_indices=[example.episode_index],
            extra_prompt=candidate,
            max_turns=args.max_turns,
            skills_dir=empty_skills_dir,
            max_workers=1,
            cache_dir=cache_dir,
            cl_env=args.clwebbench_env,
            cl_train_size=args.cl_train_size,
            cl_eval_size=args.cl_eval_size,
            seed=args.seed,
            adapter=adapter,
        )
        result = results[0]
        oa.log(result.trace_summary)
        return result.score, result_to_side_info(result, candidate, example)

    baseline_eval = evaluate_candidate_on_examples(
        benchmark=args.benchmark,
        adapter=adapter,
        prompt=initial_prompt,
        examples=valset,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
        max_workers=args.external_eval_max_workers,
        cache_dir=cache_dir,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    baseline_eval_mean = mean_score(baseline_eval)
    for result in baseline_eval:
        print_result("baseline", result)
    if test_episodes > 0:
        print(f"Baseline validation mean: {baseline_eval_mean:.4f}")
    else:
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
            reflection_lm=reflection_lm,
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
        benchmark=args.benchmark,
        adapter=adapter,
        prompt=best_prompt,
        examples=valset,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
        max_workers=args.external_eval_max_workers,
        cache_dir=cache_dir,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    optimized_eval_mean = mean_score(optimized_eval)
    for result_item in optimized_eval:
        print_result("optimized", result_item)
    if test_episodes > 0:
        print(f"Optimized validation mean: {optimized_eval_mean:.4f}")
    else:
        print(f"Optimized eval mean   : {optimized_eval_mean:.4f}")
    print(f"Improvement           : {optimized_eval_mean - baseline_eval_mean:.4f}")

    top_candidates: list[tuple[str, str, float]] = [
        ("baseline", initial_prompt, baseline_eval_mean),
        ("optimized", best_prompt, optimized_eval_mean),
    ]
    best_validation_mean = max(score for _, _, score in top_candidates)
    selected_candidates = [
        (label, prompt, score)
        for label, prompt, score in top_candidates
        if score == best_validation_mean
    ]

    test_runs: dict[str, dict[str, Any]] = {}
    if testset:
        print("")
        print(
            f"Running test split on {len(testset)} episode(s) "
            f"for validation winner(s): {', '.join(label for label, _, _ in selected_candidates)}"
        )
        for label, prompt, validation_score in selected_candidates:
            test_results = evaluate_candidate_on_examples(
                benchmark=args.benchmark,
                adapter=adapter,
                prompt=prompt,
                examples=testset,
                max_turns=args.max_turns,
                skills_dir=empty_skills_dir,
                max_workers=args.external_eval_max_workers,
                cache_dir=cache_dir,
                cl_env=args.clwebbench_env,
                cl_train_size=args.cl_train_size,
                cl_eval_size=args.cl_eval_size,
                seed=args.seed,
            )
            test_mean = mean_score(test_results)
            for result_item in test_results:
                print_result(f"{label}:test", result_item)
            print(f"{label.capitalize()} test mean     : {test_mean:.4f}")
            test_runs[label] = {
                "validation_mean": validation_score,
                "test_mean": test_mean,
                "test_results": serialize_results(test_results),
            }

    summary = {
        "benchmark": args.benchmark,
        "reflection_lm": args.reflection_lm,
        "resolved_reflection_lm": getattr(reflection_lm, "model", args.reflection_lm),
        "train_episodes": args.train_episodes,
        "eval_episodes": args.eval_episodes,
        "max_metric_calls": args.max_metric_calls,
        "reflection_minibatch_size": args.reflection_minibatch_size,
        "baseline_prompt": initial_prompt,
        "best_prompt": best_prompt,
        "baseline_eval_mean": baseline_eval_mean,
        "optimized_eval_mean": optimized_eval_mean,
        "improvement": optimized_eval_mean - baseline_eval_mean,
        "baseline_eval": serialize_results(baseline_eval),
        "optimized_eval": serialize_results(optimized_eval),
    }
    if test_episodes > 0:
        summary.update(
            {
                "validation_episodes": len(valset),
                "test_episodes": len(testset),
                "baseline_validation_mean": baseline_eval_mean,
                "optimized_validation_mean": optimized_eval_mean,
                "best_validation_mean": best_validation_mean,
                "selected_for_test": [label for label, _, _ in selected_candidates],
                "test_runs": test_runs,
            }
        )
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "baseline_prompt.txt").write_text(initial_prompt, encoding="utf-8")
    (run_dir / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")

    print("")
    print(f"Best prompt           : {run_dir / 'best_prompt.txt'}")
    print(f"Summary               : {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
