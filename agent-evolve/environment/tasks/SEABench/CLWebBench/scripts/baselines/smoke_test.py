"""
Smoke test for all three baselines (TextGrad, EvoPrompt, GEPA).

Usage
-----
  # Local mock test (no real servers needed):
  python smoke_test.py --mock

  # Real servers (run on brezel with live ICCL ports):
  python smoke_test.py \
      --server-urls http://127.0.0.1:5111 http://127.0.0.1:5112 http://127.0.0.1:5113 \
      --model-key qwen/qwen3-30b-a3b-instruct-2507

  # Run all 3 models in parallel (real servers):
  python smoke_test.py --all-models --parallel \
      --server-urls http://127.0.0.1:5111 http://127.0.0.1:5112

Task splits (paper spec):
  Train  : corpdesk_v1_001 … corpdesk_v1_100
  Val    : corpdesk_v1_101 … corpdesk_v1_112   (12 tasks)
  Test   : corpdesk_v1_113 … corpdesk_v1_132   (20 tasks)

Smoke uses tiny subsets for speed:
  Train  : 5 tasks (first 5)
  Val    : 3 tasks (101-103)
  Test   : 3 tasks (113-115)
  Iterations: 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Make sure local imports work when called directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.baselines.evaluator import SeaBenchEvaluator
from scripts.baselines.evoprompt import EvoPromptConfig, run_evoprompt
from scripts.baselines.gepa import GEPAConfig, run_gepa
from scripts.baselines.textgrad import TextGradConfig, run_textgrad
from scripts.baselines.llm_optimizer import set_dry_run

PACK_PREFIX = "corpdesk_v1_"

TRAIN_IDS  = [f"corpdesk_v1_{i:03d}" for i in range(1, 101)]
VAL_IDS    = [f"corpdesk_v1_{i:03d}" for i in range(101, 113)]
TEST_IDS   = [f"corpdesk_v1_{i:03d}" for i in range(113, 133)]

# Smoke subsets
SMOKE_TRAIN = TRAIN_IDS[:5]
SMOKE_VAL   = VAL_IDS[:3]
SMOKE_TEST  = TEST_IDS[:3]

MODELS = {
    "glm":   "z-ai/glm-5.1",
    "dpsk":  "deepseek/deepseek-v3.2",
    "qwen":  "qwen/qwen3-30b-a3b-instruct-2507",
}


def build_evaluator(args, model_key: str) -> SeaBenchEvaluator:
    return SeaBenchEvaluator(
        server_urls=args.server_urls,
        model_key=model_key,
        batch_size=args.batch_size,
        env="corpdesk",
        pack_prefix=PACK_PREFIX,
        mock=args.mock,
    )


def run_all_baselines_for_model(
    model_name: str,
    model_key: str,
    evaluator: SeaBenchEvaluator,
    n_iters: int,
    parallel_baselines: bool,
) -> dict:
    """Run TextGrad, EvoPrompt, GEPA for one model."""
    tg_cfg  = TextGradConfig(n_steps=n_iters,    train_batch_size=len(SMOKE_TRAIN), optimizer_model=model_key)
    evo_cfg = EvoPromptConfig(pop_size=3, n_generations=n_iters, train_eval_tasks=len(SMOKE_TRAIN), optimizer_model=model_key)
    gp_cfg  = GEPAConfig(pop_size=3,  n_generations=n_iters, train_eval_tasks=len(SMOKE_TRAIN), optimizer_model=model_key)

    baselines = {
        "TextGrad":  lambda: run_textgrad(evaluator, SMOKE_TRAIN, SMOKE_VAL, SMOKE_TEST, tg_cfg),
        "EvoPrompt": lambda: run_evoprompt(evaluator, SMOKE_TRAIN, SMOKE_VAL, SMOKE_TEST, evo_cfg),
        "GEPA":      lambda: run_gepa(evaluator, SMOKE_TRAIN, SMOKE_VAL, SMOKE_TEST, gp_cfg),
    }

    results = {}
    if parallel_baselines:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {pool.submit(fn): name for name, fn in baselines.items()}
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    results[name] = fut.result()
                except Exception as exc:
                    results[name] = {"error": str(exc)}
    else:
        for name, fn in baselines.items():
            print(f"\n{'='*60}")
            print(f"  Running {name} for {model_name}...")
            print(f"{'='*60}")
            t0 = time.time()
            try:
                results[name] = fn()
            except Exception as exc:
                results[name] = {"error": str(exc)}
                print(f"  ERROR: {exc}")
            print(f"  Finished {name} in {time.time()-t0:.1f}s")

    return results


def print_summary(all_results: dict) -> None:
    print("\n" + "="*70)
    print("SMOKE TEST SUMMARY")
    print("="*70)
    for model_name, baselines in all_results.items():
        print(f"\n  Model: {model_name}")
        for baseline_name, res in baselines.items():
            if "error" in res:
                print(f"    {baseline_name:12s}: ERROR — {res['error'][:60]}")
            else:
                val  = res.get("best_val_reward", float("nan"))
                test = res.get("test_reward",     float("nan"))
                print(f"    {baseline_name:12s}: val={val:.4f}  test={test:.4f}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Smoke test for SeaBench baselines")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock evaluator (no real ICCL servers needed)")
    parser.add_argument("--server-urls", nargs="+",
                        default=["http://127.0.0.1:5111"],
                        help="ICCL server URLs (one per parallel worker)")
    parser.add_argument("--model-key", default=None,
                        help="Single model to test (e.g. qwen/qwen3-30b-a3b-instruct-2507). "
                             "Defaults to qwen in smoke mode.")
    parser.add_argument("--all-models", action="store_true",
                        help="Run all 3 models (glm, dpsk, qwen)")
    parser.add_argument("--parallel", action="store_true",
                        help="Run models in parallel (requires --all-models)")
    parser.add_argument("--parallel-baselines", action="store_true",
                        help="Run the 3 baselines in parallel per model")
    parser.add_argument("--batch-size", type=int, default=15,
                        help="Max concurrent evaluations per evaluator call")
    parser.add_argument("--n-iters", type=int, default=2,
                        help="Optimization iterations per baseline")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip real LLM optimizer calls (use stub responses). "
                             "Use with --mock for fully offline testing.")
    parser.add_argument("--output", default=None,
                        help="JSON file to write results to")
    args = parser.parse_args()

    if args.dry_run:
        set_dry_run(True)
        print("DRY RUN mode: LLM optimizer calls are stubbed.")

    if args.model_key:
        models_to_run = {args.model_key.split("/")[-1]: args.model_key}
    elif args.all_models:
        models_to_run = MODELS
    else:
        models_to_run = {"qwen": MODELS["qwen"]}

    print(f"Smoke test — mock={args.mock}, models={list(models_to_run)}, "
          f"n_iters={args.n_iters}, batch_size={args.batch_size}")
    print(f"Train:{len(SMOKE_TRAIN)} Val:{len(SMOKE_VAL)} Test:{len(SMOKE_TEST)}")

    all_results = {}

    def _run_model(model_name: str, model_key: str) -> dict:
        ev = build_evaluator(args, model_key)
        return run_all_baselines_for_model(
            model_name, model_key, ev, args.n_iters, args.parallel_baselines
        )

    if args.parallel and len(models_to_run) > 1:
        with ThreadPoolExecutor(max_workers=len(models_to_run)) as pool:
            futs = {pool.submit(_run_model, name, key): name
                    for name, key in models_to_run.items()}
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    all_results[name] = fut.result()
                except Exception as exc:
                    all_results[name] = {"ERROR": str(exc)}
    else:
        for model_name, model_key in models_to_run.items():
            all_results[model_name] = _run_model(model_name, model_key)

    print_summary(all_results)

    if args.output:
        Path(args.output).write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
