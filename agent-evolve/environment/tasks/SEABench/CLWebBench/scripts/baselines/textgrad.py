"""
TextGrad baseline for SeaBench.

Reference: Yuksekgonul et al., "TextGrad: Automatic 'Differentiation' via Text"
(ICML 2024, https://arxiv.org/abs/2406.07496).

Adaptation:
  - Variable: system-prompt prepend (string)
  - Loss: 1 − avg_reward on a minibatch of train tasks
  - Backward pass: LLM produces a natural-language "gradient" describing what
    the current prepend fails to handle given the observed losses.
  - Update pass: LLM applies the gradient to produce an improved prepend.

After T steps the best prepend by val reward is returned.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from .evaluator import SeaBenchEvaluator
from .llm_optimizer import _SEABENCH_CONTEXT, _TASK_FORMAT_NOTE, llm_call


@dataclass
class TextGradConfig:
    n_steps: int = 10
    train_batch_size: int = 10      # tasks sampled per forward pass
    optimizer_model: str = "qwen/qwen3-30b-a3b-instruct-2507"
    temperature: float = 0.7
    seed: int = 42


_BACKWARD_SYSTEM = f"""{_SEABENCH_CONTEXT}

You will receive:
  - CURRENT PREPEND: the current system-prompt prepend being optimized.
  - TASK RESULTS: a list of tasks where the agent failed or scored low, with its reward.

Your job is to write a short "text gradient" — a focused critique of what the current prepend
fails to instruct the agent to do, based on the failure patterns. Be specific: name the kinds
of actions or decisions the agent likely missed. Keep the gradient under 150 words.
"""

_UPDATE_SYSTEM = f"""{_SEABENCH_CONTEXT}

You will receive:
  - CURRENT PREPEND: the current system-prompt prepend.
  - TEXT GRADIENT: a critique describing its weaknesses.

Rewrite the prepend to address the gradient. Keep it concise (under 400 words) and actionable.
{_TASK_FORMAT_NOTE}
"""


def _backward(current_prepend: str, failures: list[tuple[str, float]], model: str, temperature: float) -> str:
    failure_lines = "\n".join(f"  - {tid}: reward={r:.3f}" for tid, r in failures[:8])
    user = (
        f"CURRENT PREPEND:\n{current_prepend or '(empty)'}\n\n"
        f"TASK RESULTS (low-reward tasks):\n{failure_lines}\n\n"
        "Write the text gradient."
    )
    return llm_call(_BACKWARD_SYSTEM, user, model=model, temperature=temperature, max_tokens=300)


def _update(current_prepend: str, gradient: str, model: str, temperature: float) -> str:
    user = (
        f"CURRENT PREPEND:\n{current_prepend or '(empty)'}\n\n"
        f"TEXT GRADIENT:\n{gradient}\n\n"
        "Write the improved prepend."
    )
    return llm_call(_UPDATE_SYSTEM, user, model=model, temperature=temperature, max_tokens=800)


def run_textgrad(
    evaluator: SeaBenchEvaluator,
    train_task_ids: list[str],
    val_task_ids: list[str],
    test_task_ids: list[str],
    config: Optional[TextGradConfig] = None,
    initial_prepend: str = "",
) -> dict:
    """
    Run TextGrad optimization.

    Returns
    -------
    dict with keys:
      best_prepend, best_val_reward, test_reward,
      history (list of {step, train_reward, val_reward, prepend})
    """
    if config is None:
        config = TextGradConfig()

    rng = random.Random(config.seed)
    current = initial_prepend
    history = []
    best_val = -1.0
    best_prepend = current

    for step in range(config.n_steps):
        # Sample train minibatch
        batch = rng.sample(train_task_ids, min(config.train_batch_size, len(train_task_ids)))
        rewards = evaluator.evaluate(current, batch, run_name=f"textgrad_step{step}")
        avg_train = sum(rewards.values()) / len(rewards) if rewards else 0.0

        # Backward: compute text gradient from failures
        failures = sorted(rewards.items(), key=lambda x: x[1])  # lowest first
        gradient = _backward(current, failures, config.optimizer_model, config.temperature)

        # Update: apply gradient
        new_prepend = _update(current, gradient, config.optimizer_model, config.temperature)
        current = new_prepend.strip()

        # Val evaluation
        val_rewards = evaluator.evaluate(current, val_task_ids, run_name=f"textgrad_val{step}")
        val_avg = sum(val_rewards.values()) / len(val_rewards) if val_rewards else 0.0

        history.append({
            "step": step,
            "train_reward": avg_train,
            "val_reward": val_avg,
            "prepend": current,
        })
        print(f"  [TextGrad step {step+1}/{config.n_steps}] train={avg_train:.4f} val={val_avg:.4f}")

        if val_avg > best_val:
            best_val = val_avg
            best_prepend = current

    # Final test evaluation with best checkpoint
    test_rewards = evaluator.evaluate(best_prepend, test_task_ids, run_name="textgrad_test")
    test_avg = sum(test_rewards.values()) / len(test_rewards) if test_rewards else 0.0

    return {
        "method": "TextGrad",
        "best_prepend": best_prepend,
        "best_val_reward": best_val,
        "test_reward": test_avg,
        "history": history,
    }
