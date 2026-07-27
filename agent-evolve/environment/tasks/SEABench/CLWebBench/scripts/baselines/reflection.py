"""
Reflection baseline for SeaBench.

Reference: Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning"
(NeurIPS 2023, https://arxiv.org/abs/2303.11366).

Adaptation for prompt optimisation:
  Each step: evaluate current prepend on a train minibatch, then ask the LLM to
  directly rewrite the prepend to address observed failure patterns — in a single
  LLM call (no separate gradient/update split). This mirrors the reflexion spirit
  of having the agent "reflect" on failures and produce an improved strategy.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .evaluator import SeaBenchEvaluator
from .llm_optimizer import _SEABENCH_CONTEXT, _TASK_FORMAT_NOTE, llm_call


@dataclass
class ReflectionConfig:
    n_steps: int = 10
    train_batch_size: int = 10
    optimizer_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    temperature: float = 0.7
    seed: int = 42


_REFLECT_SYSTEM = f"""{_SEABENCH_CONTEXT}

You will receive:
  - CURRENT PREPEND: the system-prompt prepend being evaluated.
  - TASK RESULTS: tasks with their rewards (lower = worse).

Reflect on what the agent is doing wrong, then directly output an IMPROVED PREPEND
that addresses these failure patterns. The new prepend should be concrete and
actionable (under 400 words).
{_TASK_FORMAT_NOTE}
"""


def _reflect_and_update(
    current_prepend: str,
    rewards: dict[str, float],
    model: str,
    temperature: float,
) -> str:
    failures = sorted(rewards.items(), key=lambda x: x[1])  # lowest first
    lines = "\n".join(f"  {tid}: reward={r:.3f}" for tid, r in failures[:8])
    user = (
        f"CURRENT PREPEND:\n{current_prepend or '(empty)'}\n\n"
        f"TASK RESULTS (sorted by reward, lowest first):\n{lines}\n\n"
        "Write the improved prepend."
    )
    return llm_call(_REFLECT_SYSTEM, user, model=model, temperature=temperature, max_tokens=800)


def run_reflection(
    evaluator: SeaBenchEvaluator,
    train_task_ids: list[str],
    val_task_ids: list[str],
    test_task_ids: list[str],
    config: Optional[ReflectionConfig] = None,
    initial_prepend: str = "",
) -> dict:
    """
    Run Reflection optimisation.

    Returns
    -------
    dict with keys:
      best_prepend, best_val_reward, test_reward,
      history (list of {step, train_reward, val_reward, prepend})
    """
    if config is None:
        config = ReflectionConfig()

    rng = random.Random(config.seed)
    current = initial_prepend
    history = []
    best_val = -1.0
    best_prepend = current

    for step in range(config.n_steps):
        batch = rng.sample(train_task_ids, min(config.train_batch_size, len(train_task_ids)))
        rewards = evaluator.evaluate(current, batch, run_name=f"reflection_step{step}")
        avg_train = sum(rewards.values()) / len(rewards) if rewards else 0.0

        current = _reflect_and_update(
            current, rewards, config.optimizer_model, config.temperature
        ).strip()

        val_rewards = evaluator.evaluate(current, val_task_ids, run_name=f"reflection_val{step}")
        val_avg = sum(val_rewards.values()) / len(val_rewards) if val_rewards else 0.0

        history.append({
            "step": step,
            "train_reward": avg_train,
            "val_reward": val_avg,
            "prepend": current,
        })
        print(f"  [Reflection step {step+1}/{config.n_steps}] train={avg_train:.4f} val={val_avg:.4f}")

        if val_avg > best_val:
            best_val = val_avg
            best_prepend = current

    test_rewards = evaluator.evaluate(best_prepend, test_task_ids, run_name="reflection_test")
    test_avg = sum(test_rewards.values()) / len(test_rewards) if test_rewards else 0.0

    return {
        "method": "Reflection",
        "best_prepend": best_prepend,
        "best_val_reward": best_val,
        "test_reward": test_avg,
        "history": history,
    }
