#!/usr/bin/env python3
"""
Few-Shots baseline runner.

Simple non-evolve baseline: load benchmark-specific few-shot examples from
``fewshots/<benchmark>.md`` and inject them into the agent's system prompt
via the standard BenchmarkAdapter ``extra_prompt`` channel. Then run the
eval pool once and report aggregate accuracy.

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
        --eval-episodes 50 \\
        --max-turns 50

For SWE-Bench, the underlying SWEBenchAdapter routes ``pool="eval"`` to the
in-domain ``val`` split by default; override with ``SWEBENCH_EVAL_POOL=ood_val``
(or any other section in ``swebench/data/manifest.json``) when needed.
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

load_dotenv(override=True)

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_EVOLVE_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(AGENT_EVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_EVOLVE_ROOT))

from fewshots_repro.benchmark_adapters import EpisodeResult, make_adapter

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
        choices=["omni_math", "terminal_bench", "swebench", "clwebbench"],
    )
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--omni-validation-episodes", type=int, default=10)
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


def evaluate_examples(
    *,
    adapter: Any,
    extra_prompt: str,
    episodes: int,
    start_episode: int,
    max_turns: int,
    skills_dir: Path,
) -> list[EpisodeResult]:
    return [
        adapter.run_episode(
            pool="eval",
            episode_index=ep,
            extra_prompt=extra_prompt,
            max_turns=max_turns,
            skills_dir=skills_dir,
        )
        for ep in range(start_episode, start_episode + episodes)
    ]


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

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )
    omni_validation_count = args.omni_validation_episodes if args.benchmark == "omni_math" else 0
    if args.benchmark == "omni_math":
        val_episodes = min(omni_validation_count, args.eval_episodes)
        test_episodes = max(0, args.eval_episodes - val_episodes)
    else:
        val_episodes = args.eval_episodes
        test_episodes = 0

    config = {
        "benchmark": args.benchmark,
        "eval_episodes": args.eval_episodes,
        "omni_validation_episodes": args.omni_validation_episodes,
        "max_turns": args.max_turns,
        "fewshots_file": str(fewshots_path),
        "fewshots_chars": len(fewshots_text),
        "seed": args.seed,
    }

    print(f"Benchmark      : {args.benchmark}")
    print(f"Eval episodes  : {args.eval_episodes}")
    if args.benchmark == "omni_math":
        print(f"Validation/Test: {val_episodes}/{test_episodes}")
    print(f"Max turns      : {args.max_turns}")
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

    validation_results = evaluate_examples(
        adapter=adapter,
        extra_prompt=extra_prompt,
        episodes=val_episodes,
        start_episode=1,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
    )
    for result in validation_results:
        print_episode_line("validation", result)
        record = serialize_episode(result)
        ep_path = episodes_dir / f"validation_{result.episode_index:03d}.json"
        ep_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    validation_mean = mean([item.score for item in validation_results]) if validation_results else 0.0

    test_results: list[EpisodeResult] = []
    test_mean: float | None = None
    if args.benchmark == "omni_math" and test_episodes > 0:
        print("")
        print(f"Running omni-math test split on remaining {test_episodes} episode(s)")
        test_results = evaluate_examples(
            adapter=adapter,
            extra_prompt=extra_prompt,
            episodes=test_episodes,
            start_episode=val_episodes + 1,
            max_turns=args.max_turns,
            skills_dir=empty_skills_dir,
        )
        for result in test_results:
            print_episode_line("test", result)
            record = serialize_episode(result)
            ep_path = episodes_dir / f"test_{result.episode_index:03d}.json"
            ep_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        test_mean = mean([item.score for item in test_results]) if test_results else 0.0

    results = {
        "config": config,
        "validation_results": [serialize_episode(item) for item in validation_results],
        "summary": {
            "validation_episodes": val_episodes,
            "validation_mean": validation_mean,
            "test_episodes": test_episodes,
            "test_mean": test_mean,
        },
    }
    if test_results:
        results["test_results"] = [serialize_episode(item) for item in test_results]
    (run_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("")
    if args.benchmark == "omni_math":
        print(f"Validation mean: {validation_mean:.4f} over {len(validation_results)} episodes")
        if test_mean is not None:
            print(f"Test mean      : {test_mean:.4f} over {len(test_results)} episodes")
    else:
        print(f"Mean score: {validation_mean:.4f} over {len(validation_results)} episodes")
    print(f"Per-episode: {episodes_dir}/")
    print(f"Results    : {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
