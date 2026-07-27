"""
Launch all baseline experiments in parallel on brezel.

Usage (run from SeaBench/):
  python scripts/baselines/run_all_baselines.py --output results/baselines_results.json

Port allocation: divides the 123 ICCL server ports across experiments so
no two runs share a server, avoiding race conditions on shared state.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.baselines.evaluator import SeaBenchEvaluator
from scripts.baselines.textgrad import TextGradConfig, run_textgrad
from scripts.baselines.evoprompt import EvoPromptConfig, run_evoprompt
from scripts.baselines.gepa import GEPAConfig, run_gepa
from scripts.baselines.reflection import ReflectionConfig, run_reflection

# ── Task splits ────────────────────────────────────────────────────────────────
TRAIN_IDS = [f"corpdesk_v1_{i:03d}" for i in range(1, 101)]
VAL_IDS   = [f"corpdesk_v1_{i:03d}" for i in range(101, 113)]
TEST_IDS  = [f"corpdesk_v1_{i:03d}" for i in range(113, 133)]

# ── Models ─────────────────────────────────────────────────────────────────────
MODELS = {
    "qwen": "qwen/qwen3-30b-a3b-instruct-2507",
    "glm":  "z-ai/glm-5.1",
    "dpsk": "deepseek/deepseek-v3.2",
}

# ── All 123 ICCL ports on brezel ───────────────────────────────────────────────
_ALL_PORTS = [
    5001,5002,5003,5004,5005,5006,5007,5008,
    5011,5012,5013,5014,5015,5016,5017,5018,
    5021,5022,5023,5024,5025,5026,5027,5028,
    5031,5032,5033,5034,5035,5036,5037,5038,
    5041,5042,5043,5044,5045,5046,5047,5048,
    5051,5052,5053,5054,5055,5056,5057,5058,
    # 5061 is Chrome-blocked (ERR_UNSAFE_PORT); skip it
    5062,5063,5064,5065,5066,5067,5068,5069,5070,5071,5072,5073,5074,
    5081,5082,5083,5084,5085,5086,5087,5088,5089,5090,5091,5092,5093,5094,
    5095,5096,5097,5098,5099,5100,5101,5102,5103,5104,5105,5106,5107,5108,
    5111,5112,5113,5114,5115,5116,5117,5118,5119,5120,5121,5122,5123,5124,
    5125,5126,5127,5128,5129,5130,5131,5132,5133,5134,5135,5136,5137,5138,
    5139,5140,5141,5142,5143,
]

PACK_PREFIX = "corpdesk_v1_"


def _chunk_ports(n_chunks: int) -> list[list[str]]:
    """Divide ports into n_chunks roughly equal non-overlapping slices."""
    urls = [f"http://localhost:{p}" for p in _ALL_PORTS]
    size = max(1, len(urls) // n_chunks)
    chunks = []
    for i in range(n_chunks):
        start = i * size
        end = start + size if i < n_chunks - 1 else len(urls)
        chunks.append(urls[start:end])
    return chunks


def run_baseline(
    method: str,
    model_name: str,
    model_key: str,
    server_urls: list[str],
    batch_size: int,
    full_train: bool,
) -> dict:
    evaluator = SeaBenchEvaluator(
        server_urls=server_urls,
        model_key=model_key,
        batch_size=batch_size,
        env="corpdesk",
        pack_prefix=PACK_PREFIX,
    )

    train_ids = TRAIN_IDS
    # For faster iteration, optionally subsample train
    if not full_train:
        import random
        rng = random.Random(42)
        train_ids = rng.sample(TRAIN_IDS, 30)

    if method == "TextGrad":
        cfg = TextGradConfig(
            n_steps=10, train_batch_size=10, optimizer_model=model_key
        )
        return run_textgrad(evaluator, train_ids, VAL_IDS, TEST_IDS, cfg)

    elif method == "EvoPrompt":
        cfg = EvoPromptConfig(
            pop_size=6, n_generations=5, train_eval_tasks=10, optimizer_model=model_key
        )
        return run_evoprompt(evaluator, train_ids, VAL_IDS, TEST_IDS, cfg)

    elif method == "GEPA":
        cfg = GEPAConfig(
            pop_size=6, n_generations=5, train_eval_tasks=10, optimizer_model=model_key
        )
        return run_gepa(evaluator, train_ids, VAL_IDS, TEST_IDS, cfg)

    elif method == "Reflection":
        cfg = ReflectionConfig(
            n_steps=10, train_batch_size=10, optimizer_model=model_key
        )
        return run_reflection(evaluator, train_ids, VAL_IDS, TEST_IDS, cfg)

    else:
        raise ValueError(f"Unknown method: {method}")


def run_static_model(model_name: str, model_key: str, server_urls: list[str], batch_size: int) -> dict:
    """Evaluate zero-shot (empty prepend) on test set."""
    evaluator = SeaBenchEvaluator(
        server_urls=server_urls,
        model_key=model_key,
        batch_size=batch_size,
        env="corpdesk",
        pack_prefix=PACK_PREFIX,
    )
    val_rewards = evaluator.evaluate("", VAL_IDS, run_name="static_val")
    val_avg = sum(val_rewards.values()) / len(val_rewards) if val_rewards else 0.0
    test_rewards = evaluator.evaluate("", TEST_IDS, run_name="static_test")
    test_avg = sum(test_rewards.values()) / len(test_rewards) if test_rewards else 0.0
    print(f"  [Static {model_name}] val={val_avg:.4f} test={test_avg:.4f}")
    return {
        "method": "Static",
        "best_prepend": "",
        "best_val_reward": val_avg,
        "test_reward": test_avg,
    }


def print_summary(results: dict) -> None:
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    for key, res in sorted(results.items()):
        if "error" in res:
            print(f"  {key:30s}: ERROR — {str(res['error'])[:60]}")
        else:
            val  = res.get("best_val_reward", float("nan"))
            test = res.get("test_reward",     float("nan"))
            print(f"  {key:30s}: val={val:.4f}  test={test:.4f}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/baselines_results.json")
    parser.add_argument("--methods", nargs="+",
                        default=["TextGrad", "EvoPrompt", "GEPA", "Reflection"],
                        help="Which baselines to run")
    parser.add_argument("--models", nargs="+", default=list(MODELS.keys()),
                        help="Which models: qwen glm dpsk")
    parser.add_argument("--static-models", nargs="*", default=["glm"],
                        help="Run static (zero-shot) eval for these models")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Concurrent evaluations per experiment")
    parser.add_argument("--full-train", action="store_true",
                        help="Use all 100 train tasks (default: subsample 30)")
    parser.add_argument("--max-parallel", type=int, default=13,
                        help="Max experiments to run simultaneously")
    args = parser.parse_args()

    # Build experiment list
    experiments = []
    for method in args.methods:
        for mname in args.models:
            if mname in MODELS:
                experiments.append(("baseline", method, mname, MODELS[mname]))
    for mname in (args.static_models or []):
        if mname in MODELS:
            experiments.append(("static", "Static", mname, MODELS[mname]))

    n_exp = len(experiments)
    print(f"Launching {n_exp} experiments with max_parallel={args.max_parallel}")
    print(f"Methods: {args.methods}  Models: {args.models}")
    print(f"Train: {len(TRAIN_IDS)}  Val: {len(VAL_IDS)}  Test: {len(TEST_IDS)}")
    if not args.full_train:
        print("  (train subsampled to 30 tasks per eval)")

    # Partition ports
    port_chunks = _chunk_ports(n_exp)

    results = {}
    futures = {}

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        for idx, exp in enumerate(experiments):
            kind, method, mname, mkey = exp
            urls = port_chunks[idx]
            key = f"{method}/{mname}"
            print(f"  Submitting {key} → {len(urls)} ports (first: {urls[0]})")

            if kind == "static":
                fut = pool.submit(run_static_model, mname, mkey, urls, args.batch_size)
            else:
                fut = pool.submit(
                    run_baseline, method, mname, mkey, urls, args.batch_size, args.full_train
                )
            futures[fut] = key

        for fut in as_completed(futures):
            key = futures[fut]
            try:
                results[key] = fut.result()
                print(f"\n[DONE] {key}: val={results[key].get('best_val_reward', 'N/A'):.4f} "
                      f"test={results[key].get('test_reward', 'N/A'):.4f}")
            except Exception as exc:
                results[key] = {"error": str(exc)}
                print(f"\n[ERROR] {key}: {exc}")

            # Save checkpoint after each completion
            Path(args.output).write_text(
                json.dumps(results, indent=2, ensure_ascii=False)
            )

    print_summary(results)
    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
