# Adding a New Task Environment

This guide walks through adding a new benchmark/task environment to the agent-evolve framework. The architecture is designed so that **no changes are needed** in `agent/`, `evolve/`, or `main.py` — you only touch `environment/tasks/` and add a launch script.

## Prerequisites

Read the existing StepGame implementation as a reference:

```
environment/tasks/stepgame/
├── __init__.py          # register() function + package exports
├── env.py               # StepGameEnvironment(TaskEnvironment)
├── tool_library.py      # TOOL_DEFS for env_reset/observe/step/next
├── runtime.py           # resolve_stepgame() + prompt builder
└── data/                # Dataset files (optional, can also download at runtime)
```

## Step 1: Create the task package

Create `environment/tasks/<your_task>/` with four files.

### 1a. `env.py` — implement `TaskEnvironment`

```python
from __future__ import annotations
from typing import Any
from ..base import TaskEnvironment


class YourTaskEnvironment(TaskEnvironment):

    def reset(self, *, split: str = "test", seed: int | None = None, **kwargs) -> dict[str, Any]:
        """Load dataset, set cursor to first sample, return first observation."""
        # Initialize your dataset/session here.
        # Return the first observation dict.
        ...

    def observe(self) -> dict[str, Any]:
        """Return the current sample as an observation dict."""
        ...

    def step(self, *, answer: str, **kwargs) -> dict[str, Any]:
        """Score the agent's answer and return reward + metadata.

        Must include at minimum:
            reward: float    — scalar signal (used by evolve loop)
            done: bool       — whether the current sample is finished
        """
        ...

    def next_sample(self) -> dict[str, Any]:
        """Advance to the next sample and return its observation."""
        ...
```

Key points:

- `reset()` receives whatever kwargs the agent sends via `env_reset(...)`. Design your tool schema (step 1b) accordingly.
- `step()` must return a dict with at least `reward` (float). The runtime resolver (step 1c) will read this.
- `observe()` and `next_sample()` can raise if the session is exhausted.

### 1b. `tool_library.py` — define tool schemas

These schemas are injected into the LLM's tool list when your task is active.

```python
from __future__ import annotations

TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": "Initialize a YourTask session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["your_task"]},
                    "split": {"type": "string", "enum": ["train", "validation", "test"]},
                    "seed": {"type": "integer"},
                    # ... any task-specific params
                },
                "required": ["task", "split"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_observe",
            "description": "Get current YourTask observation.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": "Submit answer and get reward.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Your answer."},
                },
                "required": ["answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_next",
            "description": "Advance to next sample.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
```

The tool names **must** be `env_reset`, `env_observe`, `env_step`, `env_next` — these are the generic dispatch points in `EnvironmentRuntime`. The parameter schemas can differ per task.

### 1c. `runtime.py` — resolver and prompt builder

This file provides:

1. A **prompt builder** that generates the agent's episode instruction.
2. A **resolver function** that returns a `RuntimeTaskHandler` (or `None` if the task string doesn't match).

```python
from __future__ import annotations
import json, os
from typing import Any


def build_episode_prompt(split: str, seed: int) -> str:
    return (
        "You will solve one YourTask problem using env_* tools.\n"
        f"1) Call env_reset(task='your_task', split='{split}', seed={seed})\n"
        "2) Call env_observe() to see the problem.\n"
        "3) Reason about the answer.\n"
        "4) Call env_step(answer=YOUR_ANSWER).\n"
        "5) Output ONLY your answer.\n"
    )


def _extract_reward(trace: Any) -> dict[str, Any]:
    """Find the last env_step result in the trace."""
    for tc in reversed(getattr(trace, "tool_calls_log", []) or []):
        if tc.get("tool") == "env_step":
            try:
                return json.loads(tc.get("result_preview", "{}"))
            except Exception:
                return {}
    return {}


def resolve_your_task(task_str: str) -> Any:
    """Return a RuntimeTaskHandler if task_str matches, else None."""
    from ..runtime import RuntimeTaskHandler

    raw = (task_str or "").strip().lower()
    if raw != "your_task" and not raw.startswith("your_task:"):
        return None

    split = os.getenv("YOUR_TASK_SPLIT", "validation")
    if raw.startswith("your_task:"):
        split = raw.split(":", 1)[1].strip() or "validation"
    seed_base = int(os.getenv("YOUR_TASK_SEED", "0"))

    def build_episode_task(ep: int) -> str:
        return build_episode_prompt(split=split, seed=seed_base + ep - 1)

    def extract_outcome(trace: Any) -> float | None:
        return float(_extract_reward(trace).get("reward", 0.0) or 0.0)

    def score_trace(trace: Any) -> float:
        return float(extract_outcome(trace) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_reward(trace)
        if not data:
            return "YourTask: no env_step result"
        return f"YourTask: reward={data.get('reward')}"

    def build_validation_tasks(_: int) -> list[str]:
        n = int(os.getenv("YOUR_TASK_VAL_TASKS", "20"))
        return [
            build_episode_prompt(split="validation", seed=seed_base + 10_000 + i)
            for i in range(n)
        ]

    return RuntimeTaskHandler(
        name="your_task",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
        build_validation_tasks=build_validation_tasks,
        score_trace=score_trace,
    )
```

### 1d. `__init__.py` — export `register()`

```python
from .env import YourTaskEnvironment
from .runtime import resolve_your_task
from .tool_library import TOOL_DEFS as YOUR_TASK_TOOL_DEFS


def register(registry):
    registry.register(
        name="your_task",
        factory=lambda: YourTaskEnvironment(),
        tool_defs=YOUR_TASK_TOOL_DEFS,
        runtime_resolver=resolve_your_task,
    )
```

## Step 2: Register in the central registry

Open `environment/tasks/registry.py` and add **one import + one call** inside `_auto_register`:

```python
def _auto_register(self) -> None:
    from .stepgame import register as _register_stepgame
    _register_stepgame(self)

    # Add your task here:
    from .your_task import register as _register_your_task
    _register_your_task(self)
```

This is the **only file outside your task package** that you need to touch.

## Step 3: Create a launch script

Copy `example/run_example.sh` to `example/run_your_task.sh` and customize:

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${TASK:-your_task}"
EXPERIMENT="${EXPERIMENT:-your_task_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-10}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"

# Task-specific env vars
export YOUR_TASK_SPLIT="${YOUR_TASK_SPLIT:-validation}"
export YOUR_TASK_SEED="${YOUR_TASK_SEED:-0}"

# LLM provider (same as other scripts)
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
# ... (API key exports)

python main.py --evolve --experiment "$EXPERIMENT" --task "$TASK" \
    --episodes "$EPISODES" --evolve-every "$EVOLVE_EVERY"
```

## Verification checklist

After implementing all three steps, verify:

```bash
cd agent-evolve

# 1. Registry recognizes the new task
# NOTE: get_default_registry() returns a process-wide singleton with mutable
# state (_instances cache + _active_task). Safe for read-only introspection
# like below, but DO NOT call .reset()/.step()/.observe() on the singleton
# from concurrent threads — those methods mutate per-task state and will
# race. EnvironmentRuntime constructs its own registry per-instance precisely
# for this reason.
python -c "
from environment.tasks import get_default_registry
reg = get_default_registry()
print('Supported tasks:', reg.supported_tasks())
assert 'your_task' in reg.supported_tasks()
"

# 2. Runtime resolver works
python -c "
from environment.tasks import resolve_runtime_task
h = resolve_runtime_task('your_task')
assert h is not None and h.name == 'your_task'
print('Resolver OK:', h.name)
"

# 3. Tool defs are injected
python -c "
from environment import EnvironmentRuntime
rt = EnvironmentRuntime(active_task='your_task')
names = [t['function']['name'] for t in rt.tool_defs]
assert 'env_reset' in names
print('Tools:', names)
"

# 4. Dispatch works
python -c "
from environment import EnvironmentRuntime
import json
rt = EnvironmentRuntime(active_task='your_task')
result = rt.dispatch('env_reset', {'task': 'your_task', 'split': 'validation'})
print('Reset result:', result[:200])
"
```

## Architecture diagram

```
main.py
  │
  ├─ resolve_runtime_task("your_task")
  │       └─ registry.resolve_runtime()
  │              └─ your_task.resolve_your_task()  →  RuntimeTaskHandler
  │
  ├─ EnvironmentRuntime(active_task="your_task")
  │       └─ tool_defs  →  COMMON_TOOL_DEFS + your_task.TOOL_DEFS
  │       └─ dispatch("env_step", {...})
  │              └─ registry.step(**kw)
  │                     └─ YourTaskEnvironment.step(**kw)
  │
  └─ AgentLoop  →  uses tools  →  LLM decides when to call env_*
```

No code in `agent/`, `evolve/`, or `main.py` needs to change. The framework discovers your task through the registry, injects the right tools, and routes dispatch calls automatically.

## Tips

- **Dataset files**: You can place them under `environment/tasks/<name>/data/` or download on first use in `reset()`.
- **`env_step` kwargs**: Your tool schema can use any parameter names (not just `answer`). The dispatch passes all kwargs through to your `step()` method.
- **Multiple splits**: Use the `task_str:split` convention (e.g. `your_task:test`) for split selection, consistent with StepGame.
- **Validation tasks**: `build_validation_tasks` is used by the evolve engine to decide keep/revert. Use fixed seeds so comparisons are deterministic.
- **No validation tasks**: If you return `None` for `build_validation_tasks`, the evolve engine enters "probation" mode (keeps the skill change without scoring).
