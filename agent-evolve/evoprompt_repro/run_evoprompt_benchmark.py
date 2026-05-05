#!/usr/bin/env python3
"""
EvoPrompt-style baseline runner — DE variant (Guo et al. 2024, arXiv:2309.08532).

Maintain a population of N natural-language prompts. In each of T iterations,
DE-style operators (LLM as crossover/mutation operator) propose candidates,
which are evaluated on a fixed train-pool sub-sample (K episodes) and replace
incumbents only if fitness improves. After T generations, the argmax prompt is
run on the full eval pool.

Mirrors textgrad_repro / gepa_repro file structure: same CLI shape, empty
skills_dir convention, BenchmarkAdapter bridge to agent-evolve runtime.

DE template (paper-faithful 4-step) — see ``DE_TEMPLATE`` below.

Cost model (per-benchmark, single model):
  fitness calls = N + T*N candidates evaluated on K train episodes each
                = (1 + T) * N * K episodes
  + final eval on eval_episodes
With defaults (N=10, T=10, K=10): 1100 episodes for fitness + final eval.

Usage (run from agent-evolve/):

  python evoprompt_repro/run_evoprompt_benchmark.py \\
    --benchmark terminal_bench \\
    --pop-size 10 --num-generations 10 --fitness-k 10 \\
    --eval-episodes 88 --max-turns 50
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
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

from evoprompt_repro.benchmark_adapters import EpisodeResult, make_adapter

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

PARAPHRASE_SYSTEM = (
    "You generate diverse paraphrases of an instruction. Preserve the core guidance "
    "but vary word choice, structure, and emphasis. Output only the paraphrase, no "
    "preface, no quotes, no JSON."
)

DE_SYSTEM = (
    "You are a prompt-engineering operator that performs Differential-Evolution-style "
    "mutation and crossover on natural-language prompts. Output the final prompt "
    "bracketed with <prompt> and </prompt> tags only — no preamble, no explanation."
)

# Paper-faithful 4-step DE template (Guo 2024, Section 3.2)
DE_TEMPLATE = """Please follow the instruction step-by-step to generate a better prompt.

1. Identify the different parts between the following two Prompts:
Prompt 1: {a}
Prompt 2: {b}

2. Randomly mutate the different parts.

3. Combine the different parts with the following Prompt 3, selectively replacing the corresponding parts:
Prompt 3: {c}

4. Cross over the prompt produced in Step 3 with the following basic Prompt and generate the final improved prompt bracketed with <prompt> and </prompt>:
Basic Prompt: {p_basic}"""

PROMPT_RE = re.compile(r"<prompt>(.*?)</prompt>", re.DOTALL | re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EvoPrompt DE (Guo 2024) prompt evolution baseline for agent-evolve benchmarks.",
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=["omni_math", "terminal_bench", "swebench", "clwebbench"],
    )
    parser.add_argument("--pop-size", type=int, default=10)
    parser.add_argument("--num-generations", type=int, default=10)
    parser.add_argument("--fitness-k", type=int, default=10,
                        help="K = train episodes per fitness call (paper uses 200 NLP examples; "
                             "we use 10 agent rollouts).")
    parser.add_argument("--fitness-workers", type=int, default=None,
                        help="Parallel workers for the K fitness evals of a single prompt. "
                             "Default: same as --val-workers. K episodes are i.i.d. so "
                             "parallelizing them is paper-faithful (DE slot loop stays serial). "
                             "WARNING: for benchmarks that spin up a Docker container per "
                             "episode (terminal_bench, swebench), high values multiply concurrent "
                             "compose projects/networks. Default Docker has only ~30 address "
                             "pool slots; with --fitness-workers=10 + start-fail retry storms, "
                             "you can exhaust the pool in minutes. Configure docker daemon with "
                             "expanded `default-address-pools` (e.g. 4 × /16 size 24 = 1024 "
                             "subnets) before scaling this up. See doc 2026050501 for incident.")
    parser.add_argument("--val-episodes", type=int, default=10,
                        help="Number of val-pool episodes to score each final population "
                             "member on, in order to pick best prompt without peeking at test.")
    parser.add_argument("--val-workers", type=int, default=max(1, min(8, os.cpu_count() or 1)),
                        help="Parallel workers for val selection. Default: min(8, cpu_count).")
    parser.add_argument("--eval-episodes", type=int, default=4,
                        help="Test-pool size for the final reported number (run only on the "
                             "best-on-val prompt). Pass --eval-pool full for legacy behavior.")
    parser.add_argument("--eval-workers", type=int, default=max(1, min(8, os.cpu_count() or 1)),
                        help="Parallel workers for final eval. Default: min(8, cpu_count).")
    parser.add_argument("--eval-pool", choices=["val", "test", "full", "val18", "test70"], default="test",
                        help="Held-out pool for the final reported number. Default 'test' "
                             "uses the val/test sub-split (val for selection, test for report). "
                             "'full' = legacy (single eval pool). 'val18' / 'test70' = paper-grade "
                             "TerminalBench-2 OOD subsets (seed=12345).")
    parser.add_argument("--max-turns", type=int, default=50)
    parser.add_argument("--donor-random", action="store_true",
                        help="If set, donor c = uniform random non-self peer (paper variant). "
                             "Default: c = current population best.")
    parser.add_argument("--paraphrase-engine", default="openrouter-direct")
    parser.add_argument("--evolve-engine", default="openrouter-direct",
                        help="LLM engine for the DE template (mutation / crossover). "
                             "Default: MODEL_ID env var.")
    parser.add_argument("--evolve-max-tokens", type=int, default=8000,
                        help="Aligned with project main agent max_tokens=8000 (agent/loop.py:304). "
                             "Reasoning models need headroom for the reasoning trace plus the "
                             "<prompt> bracketed final answer.")
    parser.add_argument("--paraphrase-max-tokens", type=int, default=8000,
                        help="Same rationale as --evolve-max-tokens.")
    parser.add_argument("--output-dir", type=Path,
                        default=AGENT_EVOLVE_ROOT / "evoprompt_runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--initial-prompt-file", type=Path, default=None,
                        help="Optional file with the base default prompt (overrides DEFAULT_PROMPTS). "
                             "When set without --initial-pop-file, the population is seeded by "
                             "paraphrasing this file's contents.")
    parser.add_argument("--initial-pop-file", type=Path, default=None,
                        help="Optional file with one initial prompt per line (overrides paraphrase init).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clwebbench-env", default=os.getenv("CLWEBBENCH_ENV", "corpdesk"))
    parser.add_argument("--cl-train-size", type=int, default=50)
    parser.add_argument("--cl-eval-size", type=int, default=20)
    return parser.parse_args()


def default_initial_prompt(benchmark: str) -> str:
    return DEFAULT_PROMPTS[benchmark]


def call_llm(
    *,
    system: str,
    user: str,
    engine: Any,
    max_tokens: int,
) -> str:
    """One-shot LLM call returning text content."""
    if hasattr(engine, "chat"):
        return str(engine.chat(system=system, user=user, max_tokens=max_tokens) or "").strip()

    from agent.llm_provider import ChatCompletionParams, get_llm_provider

    params = ChatCompletionParams(
        model=str(engine),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        tools=None,
        max_tokens=max_tokens,
    )
    provider = get_llm_provider()
    resp = provider.chat_completions_create(params)
    return (resp.message.content or "").strip()


def resolve_llm(spec: str | None, *, env_prefix: str) -> Any:
    engine_spec = (spec or "").strip() or "openrouter-direct"
    if engine_spec == "openrouter-direct":
        from evoprompt_repro.openrouter_llm import OpenRouterDirectLLM

        model = os.getenv(f"{env_prefix}_OPENROUTER_MODEL", os.getenv("MODEL_ID", "openai/gpt-4o-mini"))
        temperature_raw = os.getenv(f"{env_prefix}_OPENROUTER_TEMPERATURE", "").strip()
        max_tokens_raw = os.getenv(f"{env_prefix}_OPENROUTER_MAX_TOKENS", "").strip()
        return OpenRouterDirectLLM(
            model,
            temperature=float(temperature_raw) if temperature_raw else None,
            max_tokens=int(max_tokens_raw) if max_tokens_raw else 2000,
        )
    if engine_spec.startswith("openrouter-direct:"):
        from evoprompt_repro.openrouter_llm import OpenRouterDirectLLM

        model = engine_spec.split(":", 1)[1].strip()
        if not model:
            raise ValueError("openrouter-direct:MODEL requires a non-empty model name.")
        temperature_raw = os.getenv(f"{env_prefix}_OPENROUTER_TEMPERATURE", "").strip()
        max_tokens_raw = os.getenv(f"{env_prefix}_OPENROUTER_MAX_TOKENS", "").strip()
        return OpenRouterDirectLLM(
            model,
            temperature=float(temperature_raw) if temperature_raw else None,
            max_tokens=int(max_tokens_raw) if max_tokens_raw else 2000,
        )
    return engine_spec


def extract_prompt(text: str, fallback: str) -> str:
    """Pull <prompt>...</prompt> from LLM output; return fallback if not found.

    Logs a warning on fallback so bad operator outputs are auditable from logs.
    """
    if not text:
        print("  ⚠️ extract_prompt: empty LLM output, falling back to basic prompt")
        return fallback
    match = PROMPT_RE.search(text)
    if match is None:
        print(f"  ⚠️ extract_prompt: no <prompt>...</prompt> in output (head={text[:120]!r}); fallback")
        return fallback
    extracted = match.group(1).strip()
    if not extracted:
        print("  ⚠️ extract_prompt: empty <prompt> body, falling back to basic prompt")
        return fallback
    return extracted


def init_population(
    *,
    base_prompt: str,
    pop_size: int,
    paraphrase_engine: Any,
    paraphrase_max_tokens: int,
    rng: random.Random,
    initial_pop_file: Path | None,
) -> list[str]:
    """Build the initial population: base prompt + (pop_size - 1) paraphrases."""
    if initial_pop_file is not None:
        lines = [
            ln.strip()
            for ln in initial_pop_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if len(lines) < pop_size:
            raise SystemExit(
                f"--initial-pop-file has {len(lines)} prompts; need at least {pop_size}."
            )
        return lines[:pop_size]

    population = [base_prompt]
    for i in range(pop_size - 1):
        try:
            paraphrase = call_llm(
                system=PARAPHRASE_SYSTEM,
                user=f"Generate a varied paraphrase of:\n\n{base_prompt}",
                engine=paraphrase_engine,
                max_tokens=paraphrase_max_tokens,
            )
        except Exception as exc:
            print(f"  paraphrase {i+1} failed ({exc}); falling back to base prompt.")
            paraphrase = base_prompt
        if not paraphrase.strip():
            paraphrase = base_prompt
        population.append(paraphrase)
    return population


def evaluate_member(
    *,
    adapter: Any,
    prompt_text: str,
    fitness_k: int,
    max_turns: int,
    skills_dir: Path,
    max_workers: int = 1,
) -> tuple[float, list[EpisodeResult]]:
    """Run K train episodes with this prompt; return mean score + per-episode results.

    K episodes for a single fixed prompt are i.i.d. dev-set evaluations — no
    sequential dependency per Algorithm 3 — so we may parallelize them. The DE
    generation loop itself stays sequential at the slot level (slot i+1's
    accept/reject depends on slot i), preserving paper semantics.

    max_workers=1 (default) keeps the legacy serial behavior. Set to
    min(K, host_workers) for a free wallclock speedup; the adapter's per-call
    state is read-only after init (cache fields) so thread-sharing is safe.

    INFRA COST WARNING for container-spawning benchmarks (terminal_bench, swebench):
    Each parallel rollout claims one docker network. Default docker
    `default-address-pools` allocates ~30 /20 networks; with max_workers=10 and a
    typical start-fail retry pattern (where each retry creates a new compose
    project ID without reaping the prior network promptly), the pool exhausts
    in ~5 minutes and ALL subsequent compose `up` returns "all predefined
    address pools have been fully subnetted". Symptom = `start() failed`
    storm in master log + 0 episodes producing. Mitigation: expand pool via
    /etc/docker/daemon.json:
        {"default-address-pools":[
          {"base":"172.20.0.0/16","size":24},
          {"base":"172.21.0.0/16","size":24}, ...
        ]}
    plus a `docker network prune -f` watchdog every 60s. We hit this on
    Aliyun SG ECS 2026-05-04 with 10 workers.
    """
    if max_workers <= 1 or fitness_k <= 1:
        results = [
            adapter.run_episode(
                pool="train",
                episode_index=ep,
                extra_prompt=prompt_text,
                max_turns=max_turns,
                skills_dir=skills_dir,
            )
            for ep in range(1, fitness_k + 1)
        ]
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max_workers, fitness_k)
        ) as executor:
            futures = [
                executor.submit(
                    adapter.run_episode,
                    pool="train",
                    episode_index=ep,
                    extra_prompt=prompt_text,
                    max_turns=max_turns,
                    skills_dir=skills_dir,
                )
                for ep in range(1, fitness_k + 1)
            ]
            results = [future.result() for future in futures]
        results.sort(key=lambda r: r.episode_index)
    score = mean([r.score for r in results]) if results else 0.0
    return score, results


def evaluate_prompt_parallel(
    *,
    benchmark: str,
    prompt_text: str,
    pool: str,
    episodes: int,
    max_turns: int,
    skills_dir: Path,
    cl_env: str,
    cl_train_size: int,
    cl_eval_size: int,
    seed: int,
    max_workers: int,
) -> list[EpisodeResult]:
    """Run episodes for one prompt, optionally in parallel via worker processes."""
    if episodes <= 0:
        return []

    if max_workers <= 1 or episodes == 1:
        adapter = make_adapter(
            benchmark,
            cl_env=cl_env,
            cl_train_size=cl_train_size,
            cl_eval_size=cl_eval_size,
            seed=seed,
        )
        return [
            adapter.run_episode(
                pool=pool,
                episode_index=ep,
                extra_prompt=prompt_text,
                max_turns=max_turns,
                skills_dir=skills_dir,
            )
            for ep in range(1, episodes + 1)
        ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, episodes)) as executor:
        futures = [
            executor.submit(
                _run_episode_worker,
                benchmark=benchmark,
                pool=pool,
                episode_index=ep,
                extra_prompt=prompt_text,
                max_turns=max_turns,
                skills_dir=str(skills_dir),
                cl_env=cl_env,
                cl_train_size=cl_train_size,
                cl_eval_size=cl_eval_size,
                seed=seed,
            )
            for ep in range(1, episodes + 1)
        ]
        results = [future.result() for future in futures]
    results.sort(key=lambda result: result.episode_index)
    return results


def _run_episode_worker(
    *,
    benchmark: str,
    pool: str,
    episode_index: int,
    extra_prompt: str,
    max_turns: int,
    skills_dir: str,
    cl_env: str,
    cl_train_size: int,
    cl_eval_size: int,
    seed: int,
) -> EpisodeResult:
    adapter = make_adapter(
        benchmark,
        cl_env=cl_env,
        cl_train_size=cl_train_size,
        cl_eval_size=cl_eval_size,
        seed=seed,
    )
    return adapter.run_episode(
        pool=pool,
        episode_index=episode_index,
        extra_prompt=extra_prompt,
        max_turns=max_turns,
        skills_dir=Path(skills_dir),
    )


def de_step(
    *,
    p_basic: str,
    a: str,
    b: str,
    c: str,
    engine: Any,
    max_tokens: int,
) -> str:
    """Run DE 4-step template through LLM; return extracted <prompt>...</prompt> or p_basic."""
    user_prompt = DE_TEMPLATE.format(a=a, b=b, c=c, p_basic=p_basic)
    try:
        raw = call_llm(
            system=DE_SYSTEM,
            user=user_prompt,
            engine=engine,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        print(f"  DE LLM call failed ({exc}); keeping basic prompt.")
        return p_basic
    return extract_prompt(raw, fallback=p_basic)


def sanitize_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def serialize_results(results: list[EpisodeResult]) -> list[dict[str, Any]]:
    return [
        {
            "episode_index": r.episode_index,
            "task_key": r.task_key,
            "score": r.score,
            "status_line": r.status_line,
            "tool_call_count": r.tool_call_count,
        }
        for r in results
    ]


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    # DE requires at least 3 distinct prompts to sample (a, b, c) excluding p_basic.
    if args.pop_size < 3:
        raise SystemExit(
            f"--pop-size must be >= 3 for DE sampling (got {args.pop_size}). "
            "DE needs to sample 3 distinct non-self peers."
        )

    # Default --fitness-workers to --val-workers when caller did not set it.
    if args.fitness_workers is None:
        args.fitness_workers = args.val_workers

    run_name = args.run_name or f"{args.benchmark}_evoprompt_de_{args.seed}"
    run_name = sanitize_name(run_name)
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    empty_skills_dir = run_dir / "empty_skills"
    empty_skills_dir.mkdir(parents=True, exist_ok=True)

    gens_dir = run_dir / "generations"
    gens_dir.mkdir(parents=True, exist_ok=True)

    adapter = make_adapter(
        args.benchmark,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
    )

    if args.initial_prompt_file is not None:
        base_prompt = args.initial_prompt_file.read_text(encoding="utf-8").strip()
    else:
        base_prompt = default_initial_prompt(args.benchmark)
    (run_dir / "default_prompt.txt").write_text(base_prompt, encoding="utf-8")

    paraphrase_engine = resolve_llm(args.paraphrase_engine, env_prefix="EVOPROMPT_PARAPHRASE")
    evolve_engine = resolve_llm(args.evolve_engine, env_prefix="EVOPROMPT_EVOLVE")

    config = {
        "benchmark": args.benchmark,
        "pop_size": args.pop_size,
        "num_generations": args.num_generations,
        "fitness_k": args.fitness_k,
        "fitness_workers": args.fitness_workers,
        "val_episodes": args.val_episodes,
        "eval_episodes": args.eval_episodes,
        "eval_pool": args.eval_pool,
        "max_turns": args.max_turns,
        "donor_random": args.donor_random,
        "paraphrase_engine": args.paraphrase_engine,
        "resolved_paraphrase_engine": getattr(paraphrase_engine, "model", str(paraphrase_engine)),
        "evolve_engine": args.evolve_engine,
        "resolved_evolve_engine": getattr(evolve_engine, "model", str(evolve_engine)),
        "seed": args.seed,
        "default_prompt": base_prompt,
    }
    print(f"Benchmark        : {args.benchmark}")
    print(f"Pop size / Gens  : {args.pop_size} / {args.num_generations}")
    print(f"Fitness K        : {args.fitness_k}")
    print(f"Fitness workers  : {args.fitness_workers}")
    print(f"Val workers      : {args.val_workers}")
    print(f"Eval episodes    : {args.eval_episodes}")
    print(f"Eval workers     : {args.eval_workers}")
    print(f"Max turns        : {args.max_turns}")
    print(
        "Evolve / paraphrase model: "
        f"{getattr(evolve_engine, 'model', str(evolve_engine))} / "
        f"{getattr(paraphrase_engine, 'model', str(paraphrase_engine))}"
    )
    print(f"Donor            : {'random' if args.donor_random else 'best'}")
    print(f"Run dir          : {run_dir}")
    print("")

    # Initialize population
    print("Initializing population...")
    population = init_population(
        base_prompt=base_prompt,
        pop_size=args.pop_size,
        paraphrase_engine=paraphrase_engine,
        paraphrase_max_tokens=args.paraphrase_max_tokens,
        rng=rng,
        initial_pop_file=args.initial_pop_file,
    )
    (run_dir / "initial_pop.txt").write_text(
        "\n---\n".join(population), encoding="utf-8"
    )

    # Initial fitness evaluation
    print("Evaluating initial population...")
    fitness: list[float] = []
    init_pop_dir = gens_dir / "gen_00_initial"
    init_pop_dir.mkdir(parents=True, exist_ok=True)
    for i, prompt_text in enumerate(population):
        score, results = evaluate_member(
            adapter=adapter,
            prompt_text=prompt_text,
            fitness_k=args.fitness_k,
            max_turns=args.max_turns,
            skills_dir=empty_skills_dir,
            max_workers=args.fitness_workers,
        )
        fitness.append(score)
        slot = init_pop_dir / f"slot_{i:02d}"
        slot.mkdir(parents=True, exist_ok=True)
        (slot / "prompt.txt").write_text(prompt_text, encoding="utf-8")
        (slot / "fitness.json").write_text(
            json.dumps(
                {"score": score, "episodes": serialize_results(results)},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  init slot {i}: fitness={score:.4f}")

    generations_log: list[dict[str, Any]] = []

    def snapshot_results():
        (run_dir / "results.json").write_text(
            json.dumps(
                {
                    "config": config,
                    "initial_fitness": fitness,
                    "generations": generations_log,
                    "current_population": population,
                    "current_fitness": fitness,
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    snapshot_results()

    # DE evolution loop
    for gen in range(1, args.num_generations + 1):
        gen_dir = gens_dir / f"gen_{gen:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)

        accepted = 0
        gen_record: dict[str, Any] = {
            "generation": gen,
            "candidates": [],
            "fitness_before": list(fitness),
            "best_idx_before": int(max(range(len(fitness)), key=lambda j: fitness[j])),
        }
        print(f"\n=== Generation {gen} ===")

        for i in range(args.pop_size):
            p_basic = population[i]
            best_idx = max(range(args.pop_size), key=lambda j: fitness[j])
            non_self_indices = [j for j in range(args.pop_size) if j != i]
            if args.donor_random:
                c_idx = rng.choice(non_self_indices)
            else:
                # Default: c = current best. If self IS the current best, fall
                # back to second-best (rather than random) to keep DE more
                # deterministic and closer to paper intent.
                if best_idx != i:
                    c_idx = best_idx
                else:
                    c_idx = max(non_self_indices, key=lambda j: fitness[j])
            ab_pool = [j for j in non_self_indices if j != c_idx]
            if len(ab_pool) < 2:
                ab_pool = non_self_indices
            a_idx, b_idx = rng.sample(ab_pool, 2)

            candidate = de_step(
                p_basic=p_basic,
                a=population[a_idx],
                b=population[b_idx],
                c=population[c_idx],
                engine=evolve_engine,
                max_tokens=args.evolve_max_tokens,
            )
            cand_score, cand_results = evaluate_member(
                adapter=adapter,
                prompt_text=candidate,
                fitness_k=args.fitness_k,
                max_turns=args.max_turns,
                skills_dir=empty_skills_dir,
                max_workers=args.fitness_workers,
            )

            replaced = cand_score > fitness[i]
            old_fitness = fitness[i]
            if replaced:
                population[i] = candidate
                fitness[i] = cand_score
                accepted += 1

            slot = gen_dir / f"slot_{i:02d}"
            slot.mkdir(parents=True, exist_ok=True)
            (slot / "candidate.txt").write_text(candidate, encoding="utf-8")
            (slot / "result.json").write_text(
                json.dumps(
                    {
                        "slot": i,
                        "a_idx": a_idx,
                        "b_idx": b_idx,
                        "c_idx": c_idx,
                        "candidate_fitness": cand_score,
                        "old_fitness": old_fitness,
                        "replaced": replaced,
                        "candidate_episodes": serialize_results(cand_results),
                    },
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )
            gen_record["candidates"].append({
                "slot": i,
                "a_idx": a_idx, "b_idx": b_idx, "c_idx": c_idx,
                "candidate_fitness": cand_score,
                "old_fitness": old_fitness,
                "replaced": replaced,
            })
            print(
                f"  slot={i} a={a_idx} b={b_idx} c={c_idx} "
                f"old={old_fitness:.4f} cand={cand_score:.4f} "
                f"{'ACCEPT' if replaced else 'reject'}"
            )

        gen_record["fitness_after"] = list(fitness)
        gen_record["accepted_count"] = accepted
        gen_record["best_idx_after"] = int(max(range(len(fitness)), key=lambda j: fitness[j]))
        gen_record["best_fitness_after"] = max(fitness)
        generations_log.append(gen_record)
        print(
            f"  gen {gen} done: accepted={accepted}/{args.pop_size}, "
            f"best={max(fitness):.4f} (slot {gen_record['best_idx_after']})"
        )
        snapshot_results()

    # ─── Val-based prompt selection ───────────────────────────────────────
    # Run each final pop member on val_episodes of the val pool. The prompt
    # with the highest val score is the one we promote to the test pool.
    # This avoids "selecting on train fitness" (over-fits to train pool)
    # and avoids "peeking at test" (would inflate the reported number).
    val_dir = run_dir / "val_selection"
    val_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Val selection (each pop member × {args.val_episodes} val episodes) ===")
    val_scores: list[float] = []
    val_episodes_records: list[list[dict[str, Any]]] = []
    for i, prompt_text in enumerate(population):
        per_slot_results = evaluate_prompt_parallel(
            benchmark=args.benchmark,
            prompt_text=prompt_text,
            pool="val",
            episodes=args.val_episodes,
            max_turns=args.max_turns,
            skills_dir=empty_skills_dir,
            cl_env=args.clwebbench_env,
            cl_train_size=args.cl_train_size,
            cl_eval_size=args.cl_eval_size,
            seed=args.seed,
            max_workers=args.val_workers,
        )
        slot_score = mean([r.score for r in per_slot_results]) if per_slot_results else 0.0
        val_scores.append(slot_score)
        val_episodes_records.append(serialize_results(per_slot_results))
        slot_dir = val_dir / f"slot_{i:02d}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        (slot_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
        (slot_dir / "val_score.json").write_text(
            json.dumps(
                {"score": slot_score, "episodes": serialize_results(per_slot_results)},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  val slot {i}: score={slot_score:.4f}")

    # Pick best by val score (NOT train fitness). This is the load-bearing
    # methodological commitment: model selection on val, report on test.
    best_idx = int(max(range(len(val_scores)), key=lambda j: val_scores[j]))
    best_prompt = population[best_idx]
    best_train_fitness = fitness[best_idx]
    best_val_score = val_scores[best_idx]
    (run_dir / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")

    # Final eval on test pool (or whatever --eval-pool says)
    print(
        f"\n=== Final eval (slot {best_idx}, train_fitness={best_train_fitness:.4f}, "
        f"val_score={best_val_score:.4f}, pool={args.eval_pool}) ==="
    )
    final_results = evaluate_prompt_parallel(
        benchmark=args.benchmark,
        prompt_text=best_prompt,
        pool=args.eval_pool,
        episodes=args.eval_episodes,
        max_turns=args.max_turns,
        skills_dir=empty_skills_dir,
        cl_env=args.clwebbench_env,
        cl_train_size=args.cl_train_size,
        cl_eval_size=args.cl_eval_size,
        seed=args.seed,
        max_workers=args.eval_workers,
    )
    for result in final_results:
        print(
            f"  {args.eval_pool} ep={result.episode_index} task={result.task_key} score={result.score:.4f} "
            f"tools={result.tool_call_count}"
        )
    final_mean = mean([r.score for r in final_results]) if final_results else 0.0

    final_eval_record = {
        "best_idx": best_idx,
        "best_train_fitness": best_train_fitness,
        "best_val_score": best_val_score,
        "best_prompt": best_prompt,
        "eval_pool": args.eval_pool,
        "final_eval_mean": final_mean,
        "final_eval_episodes": serialize_results(final_results),
        "val_scores_by_slot": val_scores,
    }
    (run_dir / "final_eval.json").write_text(
        json.dumps(final_eval_record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "config": config,
        "initial_fitness": [
            json.loads((gens_dir / "gen_00_initial" / f"slot_{i:02d}" / "fitness.json").read_text())["score"]
            for i in range(args.pop_size)
        ],
        "generations": generations_log,
        "final_population": population,
        "final_fitness": fitness,
        "val_scores_by_slot": val_scores,
        "val_episodes_by_slot": val_episodes_records,
        "best_idx": best_idx,
        "best_prompt": best_prompt,
        "best_train_fitness": best_train_fitness,
        "best_val_score": best_val_score,
        "eval_pool": args.eval_pool,
        "final_eval_mean": final_mean,
    }
    (run_dir / "results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nFinished.")
    print(f"Best slot          : {best_idx} (selected by val score)")
    print(f"Best train fitness : {best_train_fitness:.4f}")
    print(f"Best val score     : {best_val_score:.4f}")
    print(f"Final {args.eval_pool} mean: {final_mean:.4f}")
    print(f"Best prompt        : {run_dir / 'best_prompt.txt'}")
    print(f"Results            : {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
