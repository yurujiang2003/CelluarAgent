"""
EvoPrompt baseline for SeaBench (Differential Evolution variant).

Reference: Chen et al., "EvoPrompting: Language Models for Code-Level Neural Architecture Search"
and Guo et al., "EvoPrompt: Language Model Evolutionary Prompt Optimization" (AAAI 2024,
https://arxiv.org/abs/2309.14333).

Adaptation (DE variant):
  For each individual P_i in the population:
    - Pick 3 distinct random peers P_a, P_b, P_c
    - Mutant = LLM("combine/improve P_a given contrast with P_b and P_c")
    - Keep mutant if eval(mutant) >= eval(P_i)   [greedy selection]
  Run G generations; return the best individual on val.

Population is initialized with:
  - One empty prepend (zero-shot baseline)
  - (pop_size - 1) LLM-generated seed prompts from a single "brainstorm" call
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .evaluator import SeaBenchEvaluator
from .llm_optimizer import _SEABENCH_CONTEXT, _TASK_FORMAT_NOTE, llm_call


@dataclass
class EvoPromptConfig:
    pop_size: int = 6
    n_generations: int = 5
    train_eval_tasks: int = 10      # tasks per individual per generation
    optimizer_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    temperature: float = 0.8
    seed: int = 42


_SEED_SYSTEM = f"""{_SEABENCH_CONTEXT}

Generate {'{n}'} distinct short system-prompt prepends for a web-browsing agent on SeaBench.
Each prepend should offer a different strategy or focus area (navigation, form filling,
error recovery, state tracking, etc.). Separate prepends with the delimiter: ===SPLIT===
{_TASK_FORMAT_NOTE.replace("The entire response", "Each prepend")}
"""

_MUTATE_SYSTEM = f"""{_SEABENCH_CONTEXT}

You will receive three candidate prepends (A, B, C) and their estimated quality.
Create a NEW prepend that:
  1. Keeps the strongest ideas from A (highest quality).
  2. Incorporates useful elements from B and C not already in A.
  3. Removes or rewrites anything that overlaps poorly with task requirements.

Keep the result under 400 words and maximally actionable.
{_TASK_FORMAT_NOTE}
"""


def _init_population(pop_size: int, model: str) -> list[str]:
    n_seed = pop_size - 1
    system = _SEED_SYSTEM.replace("{n}", str(n_seed))
    user = f"Generate {n_seed} distinct prepends, separated by ===SPLIT===."
    raw = llm_call(system, user, model=model, temperature=0.9, max_tokens=2000)
    parts = [p.strip() for p in raw.split("===SPLIT===") if p.strip()]
    while len(parts) < n_seed:
        parts.append("")  # pad with empty if LLM returned fewer
    return [""] + parts[:n_seed]  # prepend empty as individual #0


def _mutate(pa: str, pb: str, pc: str, score_a: float, score_b: float, score_c: float,
            model: str, temperature: float) -> str:
    user = (
        f"A (score={score_a:.3f}):\n{pa or '(empty)'}\n\n"
        f"B (score={score_b:.3f}):\n{pb or '(empty)'}\n\n"
        f"C (score={score_c:.3f}):\n{pc or '(empty)'}\n\n"
        "Write the new prepend."
    )
    return llm_call(_MUTATE_SYSTEM, user, model=model, temperature=temperature, max_tokens=800)


def run_evoprompt(
    evaluator: SeaBenchEvaluator,
    train_task_ids: list[str],
    val_task_ids: list[str],
    test_task_ids: list[str],
    config: Optional[EvoPromptConfig] = None,
    initial_prepend: str = "",
) -> dict:
    """
    Run EvoPrompt (DE variant) optimization.

    Returns
    -------
    dict with keys:
      best_prepend, best_val_reward, test_reward,
      history (list of {generation, population_rewards, best_reward})
    """
    if config is None:
        config = EvoPromptConfig()

    rng = random.Random(config.seed)

    # Initialize population
    print("  [EvoPrompt] Initializing population...")
    population = _init_population(config.pop_size, config.optimizer_model)
    if initial_prepend:
        population[0] = initial_prepend

    # Initial fitness evaluation
    batch_tasks = rng.sample(train_task_ids, min(config.train_eval_tasks, len(train_task_ids)))
    fitness = []
    for i, ind in enumerate(population):
        r = evaluator.avg_reward(ind, batch_tasks, run_name=f"evoprompt_init{i}")
        fitness.append(r)
        print(f"  [EvoPrompt] init individual {i}: reward={r:.4f}")

    history = []
    best_val = -1.0
    best_prepend = population[0]

    for gen in range(config.n_generations):
        new_population = list(population)
        new_fitness = list(fitness)

        for i in range(config.pop_size):
            # Pick 3 peers (with replacement if pop_size < 4)
            peers = [j for j in range(config.pop_size) if j != i]
            k = min(3, len(peers))
            sampled = rng.sample(peers, k)
            # Pad with repetition if needed
            while len(sampled) < 3:
                sampled.append(rng.choice(peers))
            a_idx, b_idx, c_idx = sampled
            # Sort by fitness descending so A is best
            abc = sorted(
                [(a_idx, fitness[a_idx]), (b_idx, fitness[b_idx]), (c_idx, fitness[c_idx])],
                key=lambda x: x[1], reverse=True
            )
            a_idx, score_a = abc[0]
            b_idx, score_b = abc[1]
            c_idx, score_c = abc[2]

            mutant = _mutate(
                population[a_idx], population[b_idx], population[c_idx],
                score_a, score_b, score_c,
                config.optimizer_model, config.temperature,
            ).strip()

            # Evaluate mutant
            batch = rng.sample(train_task_ids, min(config.train_eval_tasks, len(train_task_ids)))
            mutant_r = evaluator.avg_reward(mutant, batch, run_name=f"evoprompt_g{gen}_i{i}")

            # Greedy selection
            if mutant_r >= fitness[i]:
                new_population[i] = mutant
                new_fitness[i] = mutant_r

        population = new_population
        fitness = new_fitness
        best_idx = max(range(config.pop_size), key=lambda j: fitness[j])
        print(f"  [EvoPrompt gen {gen+1}/{config.n_generations}] best_train={fitness[best_idx]:.4f}")

        # Val snapshot
        val_r = evaluator.avg_reward(population[best_idx], val_task_ids,
                                     run_name=f"evoprompt_val{gen}")
        history.append({
            "generation": gen,
            "population_rewards": list(fitness),
            "best_train_reward": fitness[best_idx],
            "val_reward": val_r,
        })

        if val_r > best_val:
            best_val = val_r
            best_prepend = population[best_idx]

    # Test evaluation
    test_rewards = evaluator.evaluate(best_prepend, test_task_ids, run_name="evoprompt_test")
    test_avg = sum(test_rewards.values()) / len(test_rewards) if test_rewards else 0.0

    return {
        "method": "EvoPrompt",
        "best_prepend": best_prepend,
        "best_val_reward": best_val,
        "test_reward": test_avg,
        "history": history,
    }
