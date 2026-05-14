"""IFEval task package.

Wires Google's IFEval instruction-following benchmark
(``google-research/instruction_following_eval``, dataset
``google/IFEval``, 541 prompts) into the
``TaskEnvironmentRegistry``. The vendored verifier lives under
``ifeval_lib`` and is invoked from ``env.py`` / ``evaluator.py``.

To enable IFEval at the registry level, the central
``environment/tasks/registry.py`` imports this ``register`` function in
``_auto_register`` — no other wiring needed elsewhere in the codebase.

We use IFEval primarily as the **OOD benchmark** for IFBench-evolved
skills:
- IFBench provides 58 hard, novel constraint families used to train /
  evolve the agent.
- IFEval provides 25 *original* constraint families that the agent
  has never been trained against, so it is a clean test of whether
  IFBench-evolved skills generalize across instruction-following
  tasks (positive transfer) instead of overfitting to IFBench's
  exact constraint vocabulary.
"""

from __future__ import annotations

from .env import IFEvalEnvironment
from .runtime import build_single_episode_task_prompt, resolve_ifeval
from .tool_library import TOOL_DEFS as IFEVAL_TOOL_DEFS


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="ifeval",
        factory=lambda: IFEvalEnvironment(),
        tool_defs=IFEVAL_TOOL_DEFS,
        runtime_resolver=resolve_ifeval,
    )


__all__ = [
    "IFEvalEnvironment",
    "build_single_episode_task_prompt",
    "resolve_ifeval",
    "IFEVAL_TOOL_DEFS",
    "register",
]
