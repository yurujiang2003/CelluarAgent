"""
GEPA baseline for SeaBench.

Reference: Agrawal et al., "GEPA: Reflective Prompt Evolution can Outperform
Reinforcement Learning" (ICLR 2026, https://openreview.net/forum?id=RQm2KQTM5r).

Adaptation:
  GEPA uses trajectory-level reflective feedback and a Genetic-Pareto search.
  Two objectives: (1) reward (maximize), (2) prompt length (minimize).
  We maintain a Pareto front; at the end we pick the val-optimal individual.

  Each generation:
    1. For each individual: run train tasks, collect per-task trajectory summaries.
    2. LLM produces a "reflection" over the trajectory failures.
    3. LLM proposes a child prompt using reflection + genetic crossover with another individual.
    4. Update Pareto front.

  Trajectory summary = (task_id, reward, last_action_or_error) for lightweight feedback.
  Since we only have task_result.json (no full trace), we approximate with reward alone
  and construct reflective feedback based on reward patterns.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .evaluator import SeaBenchEvaluator
from .llm_optimizer import _SEABENCH_CONTEXT, _TASK_FORMAT_NOTE, llm_call


@dataclass
class GEPAConfig:
    pop_size: int = 6
    n_generations: int = 5
    train_eval_tasks: int = 10
    optimizer_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    temperature: float = 0.7
    seed: int = 42


def _dominates(a: tuple, b: tuple) -> bool:
    """Return True if individual a Pareto-dominates b.
    Objectives: (reward↑, -length↑ i.e. shorter is better)."""
    a_reward, a_len = a
    b_reward, b_len = b
    return (a_reward >= b_reward and a_len <= b_len) and (a_reward > b_reward or a_len < b_len)


def _pareto_front(individuals: list[dict]) -> list[dict]:
    """Filter to the Pareto-optimal subset."""
    front = []
    for i, ind in enumerate(individuals):
        dominated = False
        for j, other in enumerate(individuals):
            if i != j and _dominates(
                (other["reward"], len(other["prepend"])),
                (ind["reward"],   len(ind["prepend"])),
            ):
                dominated = True
                break
        if not dominated:
            front.append(ind)
    return front


_REFLECT_SYSTEM = f"""{_SEABENCH_CONTEXT}

You will receive:
  - CURRENT PREPEND: the prepend being evaluated.
  - TASK REWARDS: task_id → reward pairs from a batch of training tasks.

Write a short "reflection" (under 120 words) that:
  1. Identifies failure patterns (tasks with low reward).
  2. Hypothesises what the current prepend fails to instruct the agent to do.
  3. Proposes 2-3 concrete additions or changes that would fix the gaps.
"""

_CROSSOVER_SYSTEM = f"""{_SEABENCH_CONTEXT}

You will receive:
  - PARENT A: a prompt prepend with its reflection on failures.
  - PARENT B: another prepend.

Create a CHILD prepend that:
  1. Takes the best actionable instructions from both parents.
  2. Incorporates the improvements suggested in Parent A's reflection.
  3. Avoids redundancy; the result should be ≤ 400 words.
{_TASK_FORMAT_NOTE}
"""


def _reflect(prepend: str, task_rewards: dict[str, float], model: str, temperature: float) -> str:
    reward_lines = "\n".join(f"  {tid}: {r:.3f}" for tid, r in sorted(task_rewards.items(), key=lambda x: x[1])[:10])
    user = (
        f"CURRENT PREPEND:\n{prepend or '(empty)'}\n\n"
        f"TASK REWARDS:\n{reward_lines}\n\n"
        "Write the reflection."
    )
    return llm_call(_REFLECT_SYSTEM, user, model=model, temperature=temperature, max_tokens=300)


def _crossover(prepend_a: str, reflection_a: str, prepend_b: str, model: str, temperature: float) -> str:
    user = (
        f"PARENT A:\n{prepend_a or '(empty)'}\n\nREFLECTION ON A:\n{reflection_a}\n\n"
        f"PARENT B:\n{prepend_b or '(empty)'}\n\n"
        "Write the child prepend."
    )
    return llm_call(_CROSSOVER_SYSTEM, user, model=model, temperature=temperature, max_tokens=800)


def run_gepa(
    evaluator: SeaBenchEvaluator,
    train_task_ids: list[str],
    val_task_ids: list[str],
    test_task_ids: list[str],
    config: Optional[GEPAConfig] = None,
    initial_prepend: str = "",
) -> dict:
    """
    Run GEPA optimization.

    Returns
    -------
    dict with keys:
      best_prepend, best_val_reward, test_reward,
      history (list of {generation, pareto_size, best_reward})
    """
    if config is None:
        config = GEPAConfig()

    rng = random.Random(config.seed)

    # Initialize population with diverse seeds using LLM
    from .evoprompt import _init_population
    population_prepends = _init_population(config.pop_size, config.optimizer_model)
    if initial_prepend:
        population_prepends[0] = initial_prepend

    # Initial evaluation
    archive: list[dict] = []
    batch_tasks = rng.sample(train_task_ids, min(config.train_eval_tasks, len(train_task_ids)))
    print("  [GEPA] Initializing population...")
    for i, prep in enumerate(population_prepends):
        rewards = evaluator.evaluate(prep, batch_tasks, run_name=f"gepa_init{i}")
        avg_r = sum(rewards.values()) / len(rewards) if rewards else 0.0
        archive.append({"prepend": prep, "reward": avg_r, "rewards_dict": rewards})
        print(f"  [GEPA] init individual {i}: reward={avg_r:.4f}")

    history = []
    best_val = -1.0
    best_prepend = archive[0]["prepend"]

    for gen in range(config.n_generations):
        front = _pareto_front(archive)
        new_individuals = []

        # Generate config.pop_size children
        for i in range(config.pop_size):
            # Pick two parents from Pareto front (or full archive if front is small)
            pool = front if len(front) >= 2 else archive
            sampled = rng.sample(pool, min(2, len(pool)))
            while len(sampled) < 2:
                sampled.append(rng.choice(pool))
            pa, pb = sampled[0], sampled[1]

            # Reflect on parent A's failures
            reflection = _reflect(
                pa["prepend"], pa.get("rewards_dict", {}),
                config.optimizer_model, config.temperature,
            )
            # Crossover
            child_prep = _crossover(
                pa["prepend"], reflection, pb["prepend"],
                config.optimizer_model, config.temperature,
            ).strip()

            # Evaluate child
            batch = rng.sample(train_task_ids, min(config.train_eval_tasks, len(train_task_ids)))
            child_rewards = evaluator.evaluate(child_prep, batch, run_name=f"gepa_g{gen}_c{i}")
            child_r = sum(child_rewards.values()) / len(child_rewards) if child_rewards else 0.0
            new_individuals.append({"prepend": child_prep, "reward": child_r, "rewards_dict": child_rewards})

        # Update archive: keep Pareto front of (archive ∪ new_individuals)
        combined = archive + new_individuals
        archive = _pareto_front(combined)
        # Cap archive size to avoid explosion
        if len(archive) > config.pop_size * 3:
            archive = sorted(archive, key=lambda x: x["reward"], reverse=True)[: config.pop_size * 2]

        best_in_archive = max(archive, key=lambda x: x["reward"])
        print(f"  [GEPA gen {gen+1}/{config.n_generations}] pareto_size={len(archive)} best_train={best_in_archive['reward']:.4f}")

        # Val evaluation for best archive individual
        val_r = evaluator.avg_reward(best_in_archive["prepend"], val_task_ids,
                                     run_name=f"gepa_val{gen}")
        history.append({
            "generation": gen,
            "pareto_size": len(archive),
            "best_train_reward": best_in_archive["reward"],
            "val_reward": val_r,
        })

        if val_r > best_val:
            best_val = val_r
            best_prepend = best_in_archive["prepend"]

    # Also val-evaluate all Pareto front members and pick best
    for ind in archive:
        vr = evaluator.avg_reward(ind["prepend"], val_task_ids, run_name="gepa_final_val")
        if vr > best_val:
            best_val = vr
            best_prepend = ind["prepend"]

    # Test evaluation
    test_rewards = evaluator.evaluate(best_prepend, test_task_ids, run_name="gepa_test")
    test_avg = sum(test_rewards.values()) / len(test_rewards) if test_rewards else 0.0

    return {
        "method": "GEPA",
        "best_prepend": best_prepend,
        "best_val_reward": best_val,
        "test_reward": test_avg,
        "history": history,
    }
