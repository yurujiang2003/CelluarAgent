"""AlpacaEval task package — registers BOTH variants as separate tasks.

We expose two registry entries that share most of their wiring but
differ in:
- the ``variant`` arg passed to the env factory (selects the
  reference set), and
- the registered task name + tool defs (so the agent's tool list
  shows the right ``env_reset(task='alpaca_eval' | 'alpaca_eval_2')``
  enum).

Both share:
- ``runtime_resolver`` (one ``resolve_alpaca_eval`` handles both URI
  prefixes),
- the underlying ``AlpacaEvalEnvironment`` class,
- the LLM judge logic in ``judge.py``.
"""
from __future__ import annotations

from .env import AlpacaEvalEnvironment
from .runtime import build_single_episode_task_prompt, resolve_alpaca_eval
from .tool_library import TOOL_DEFS_V1, TOOL_DEFS_V2


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="alpaca_eval",
        factory=lambda: AlpacaEvalEnvironment(variant="alpaca_eval"),
        tool_defs=TOOL_DEFS_V1,
        runtime_resolver=resolve_alpaca_eval,
    )
    registry.register(  # type: ignore[attr-defined]
        name="alpaca_eval_2",
        factory=lambda: AlpacaEvalEnvironment(variant="alpaca_eval_2"),
        tool_defs=TOOL_DEFS_V2,
        # NOTE: ``runtime_resolver`` is run by the registry against
        # **every** task string until one returns non-None. Since
        # ``resolve_alpaca_eval`` matches both ``alpaca_eval`` and
        # ``alpaca_eval_2``, registering it under both entries is
        # safe (idempotent — the registry stops at the first match).
        runtime_resolver=resolve_alpaca_eval,
    )


__all__ = [
    "AlpacaEvalEnvironment",
    "build_single_episode_task_prompt",
    "resolve_alpaca_eval",
    "TOOL_DEFS_V1",
    "TOOL_DEFS_V2",
    "register",
]
