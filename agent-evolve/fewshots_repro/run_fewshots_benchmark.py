#!/usr/bin/env python3
"""
Few-Shots baseline runner.

Simple non-evolve baseline: load benchmark-specific few-shot examples from
``fewshots/<benchmark>.md`` and inject them into the agent's system prompt
via the standard BenchmarkAdapter ``extra_prompt`` channel. Then run one
benchmark pool (for example ``val`` or ``test``) once and report aggregate
accuracy.

Mirrors textgrad_repro / gepa_repro / evoprompt_repro / reflexion_repro file
structure: same CLI shape, same empty_skills_dir convention, shared
BenchmarkAdapter bridge to agent-evolve runtime. The only difference is that
the optimizable artifact is a *static* per-benchmark text file rather than a
prompt being optimized at runtime.

Few-shot files live in:
    fewshots_repro/fewshots/<benchmark>.md

Edit those files to fill in benchmark-specific examples. Authoring rules:
- HTML comments (``<!-- ... -->``) are stripped before injection so authors
  can leave human-facing instructions that the agent never sees.
- The sentinel string ``__FILL_ME_IN__`` must be removed before the runner
  will start; this guards against accidentally evaluating against the
  unfilled template.

Usage (run from agent-evolve/):

    python fewshots_repro/run_fewshots_benchmark.py \\
        --benchmark omni_math \\
        --pool val \\
        --eval-episodes 50 \\
        --max-turns 50

Pool routing is benchmark-specific. The few-shot launch scripts use repeated
``val`` runs for model selection, then rerun the best seed(s) on ``test``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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

from fewshots_repro.benchmark_adapters import EpisodeResult, make_adapter, run_episodes_for_prompt

FEWSHOTS_DIR = Path(__file__).resolve().parent / "fewshots"
PLACEHOLDER_SENTINEL = "__FILL_ME_IN__"
# Strip ``<!-- ... -->`` HTML comments so authors can leave human-facing
# instructions in the .md files without leaking them into the agent prompt.
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Few-shot prompt baseline for agent-evolve benchmarks.",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["omni_math", "terminal_bench", "swebench", "clwebbench", "ifbench", "ifeval", "alpaca_eval", "alpaca_eval_2"],
    )
    parser.add_argument(
        "--pool",
        default="val",
        help=(
            "Benchmark pool to run. Standard values: train, val, test, eval. "
            "For SWE-Bench, also accepts the concrete pool names listed in "
            "SWEBenchAdapter._SUPPORTED_POOLS (e.g. 'val_small15', 'val_test35', "
            "'ood_val'). The adapter validates the value at runtime."
        ),
    )
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument(
        "--fewshots-file", type=Path, default=None,
        help="Override the few-shot file. Default: fewshots/<benchmark>.md.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=AGENT_EVOLVE_ROOT / "fewshots_runs",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clwebbench-env", default=os.getenv("CLWEBBENCH_ENV", "shopping"))
    parser.add_argument("--cl-train-size", type=int, default=50)
    parser.add_argument("--cl-eval-size", type=int, default=20)
    parser.add_argument(
        "--max-workers", type=int, default=1,
        help="Number of episodes to run in parallel via ProcessPoolExecutor. "
             "Defaults to 1 (sequential, identical to legacy behavior). "
             "Increase only for SWE-Bench: each worker spawns its own Docker "
             "session, so non-SWE-Bench benchmarks should keep this at 1.",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Per-episode cache directory. When set, completed (pool, episode, "
             "prompt+max_turns) results are reused on resume. Defaults to "
             "<run_dir>/episode_cache when omitted.",
    )
    return parser.parse_args()


def load_fewshots(benchmark: str, override: Path | None) -> tuple[Path, str]:
    """Read the few-shot markdown file, strip HTML comments, validate sentinel."""
    path = override if override is not None else FEWSHOTS_DIR / f"{benchmark}.md"
    if not path.exists():
        raise SystemExit(f"Few-shots file not found: {path}")

    raw = path.read_text(encoding="utf-8")
    stripped = _HTML_COMMENT_RE.sub("", raw).strip()
    if not stripped:
        raise SystemExit(
            f"Few-shots file is empty after stripping HTML comments: {path}\n"
            "Edit it to add benchmark-specific examples before running this baseline."
        )
    if PLACEHOLDER_SENTINEL in stripped:
        raise SystemExit(
            f"Few-shots file still contains the {PLACEHOLDER_SENTINEL!r} placeholder: {path}\n"
            "Replace the placeholder with real worked examples (and remove the sentinel) "
            "before running this baseline. The sentinel exists precisely so we don't "
            "accidentally evaluate against an unfilled template."
        )
    return path, stripped


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def print_episode_line(prefix: str, result: EpisodeResult) -> None:
    print(
        f"{prefix} ep={result.episode_index} task={result.task_key} "
        f"score={result.score:.4f} tools={result.tool_call_count}"
    )


def serialize_episode(result: EpisodeResult) -> dict[str, Any]:
    return {
        "episode_index": result.episode_index,
        "task_key": result.task_key,
        "score": result.score,
        "status_line": result.status_line,
        "evidence": result.evidence,
        "tool_call_count": result.tool_call_count,
        "trace_summary": result.trace_summary,
        "final_response": result.final_response,
    }


def metric_average(results: list[EpisodeResult], key: str) -> float | None:
    values = [
        float(item.metrics[key])
        for item in results
        if item.metrics.get(key) is not None
    ]
    if not values:
        return None
    return mean(values)


def evaluate_examples(
    *,
    benchmark: str,
    adapter: Any,
    pool: str,
    extra_prompt: str,
    episodes: int,
    start_episode: int,
    max_turns: int,
    skills_dir: Path,
    max_workers: int,
    cache_dir: Path | None,
    cl_env: str,
    cl_train_size: int,
    cl_eval_size: int,
    seed: int,
) -> list[EpisodeResult]:
    return run_episodes_for_prompt(
        benchmark=benchmark,
        pool=pool,
        episode_indices=list(range(start_episode, start_episode + episodes)),
        extra_prompt=extra_prompt,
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


def main() -> None:
    args = parse_args()
    fewshots_path, fewshots_text = load_fewshots(args.benchmark, args.fewshots_file)

    run_name = args.run_name or f"{args.benchmark}_fewshots_{args.seed}"
    run_name = sanitize_name(run_name)
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    empty_skills_dir = run_dir / "empty_skills"
    empty_skills_dir.mkdir(parents=True, exist_ok=True)

    episodes_dir = run_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = args.cache_dir if args.cache_dir is not None else run_dir / "episode_cache"

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    config = {
        "benchmark": args.benchmark,
        "pool": args.pool,
        "eval_episodes": args.eval_episodes,
        "max_turns": args.max_turns,
        "fewshots_file": str(fewshots_path),
        "fewshots_chars": len(fewshots_text),
        "seed": args.seed,
        "max_workers": args.max_workers,
        "cache_dir": str(cache_dir),
    }

    print(f"Benchmark      : {args.benchmark}")
    print(f"Pool           : {args.pool}")
    print(f"Eval episodes  : {args.eval_episodes}")
    print(f"Max turns      : {args.max_turns}")
    print(f"Max workers    : {args.max_workers}")
    print(f"Cache dir      : {cache_dir}")
    print(f"Few-shots file : {fewshots_path} ({len(fewshots_text)} chars)")
    print(f"Run dir        : {run_dir}")
    print("")

    # Snapshot the actual injected text for reproducibility (helps when the
    # source markdown is edited later between runs).
    (run_dir / "fewshots_used.md").write_text(fewshots_text, encoding="utf-8")

    extra_prompt = (
        "Reference few-shot examples for this benchmark. Use them to learn "
        "the expected reasoning style, output format, and verification "
        "discipline; do not copy them verbatim.\n\n"
        f"{fewshots_text}"
    )

    pool_results = evaluate_examples(
        benchmark=args.benchmark,
        adapter=adapter,
        pool=args.pool,
        extra_prompt=extra_prompt,
        episodes=args.eval_episodes,
        start_episode=1,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
        max_workers=args.max_workers,
        cache_dir=cache_dir,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    for result in pool_results:
        print_episode_line(args.pool, result)
        record = serialize_episode(result)
        ep_path = episodes_dir / f"{args.pool}_{result.episode_index:03d}.json"
        ep_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    pool_mean = mean([item.score for item in pool_results]) if pool_results else 0.0

    summary: dict[str, Any] = {
        "pool": args.pool,
        "episodes": len(pool_results),
        "mean_score": pool_mean,
    }
    if args.benchmark == "clwebbench":
        summary["binary_mean"] = metric_average(pool_results, "binary_reward")
        summary["fractional_mean"] = metric_average(pool_results, "fractional_reward")

    results = {
        "config": config,
        "pool_results": [serialize_episode(item) for item in pool_results],
        "summary": summary,
    }
    (run_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("")
    print(f"{args.pool} mean: {pool_mean:.4f} over {len(pool_results)} episodes")
    print(f"Per-episode: {episodes_dir}/")
    print(f"Results    : {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
