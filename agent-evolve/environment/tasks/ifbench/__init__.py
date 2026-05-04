"""IFBench task package.

Wires Allen AI's IFBench instruction-following benchmark into the
``TaskEnvironmentRegistry``. The vendored verifier lives under
``ifbench_lib`` and is invoked from ``env.py`` / ``evaluator.py``.

To enable IFBench at the registry level, the central
``environment/tasks/registry.py`` imports this ``register`` function in
``_auto_register`` — no other wiring needed elsewhere in the codebase.
"""

from __future__ import annotations

from .env import IFBenchEnvironment
from .runtime import build_single_episode_task_prompt, resolve_ifbench
from .tool_library import TOOL_DEFS as IFBENCH_TOOL_DEFS


def register(registry: object) -> None:
    registry.register(  # type: ignore[attr-defined]
        name="ifbench",
        factory=lambda: IFBenchEnvironment(),
        tool_defs=IFBENCH_TOOL_DEFS,
        runtime_resolver=resolve_ifbench,
    )


__all__ = [
    "IFBenchEnvironment",
    "build_single_episode_task_prompt",
    "resolve_ifbench",
    "IFBENCH_TOOL_DEFS",
    "register",
]
