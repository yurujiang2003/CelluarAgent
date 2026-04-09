"""Tool schema for StepGame (task-isolated).

Preference A: only inject the current task's tool defs.
We expose only the generic env_* tools required to interact with StepGame.
"""

from __future__ import annotations


TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": "Initialize StepGame session and return first observation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["stepgame"]},
                    "split": {"type": "string", "enum": ["train", "validation", "test"]},
                    "seed": {"type": "integer"},
                    "shuffle": {"type": "boolean"},
                    "limit": {"type": "integer"},
                },
                "required": ["task", "split"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_observe",
            "description": "Get current StepGame observation.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": "Submit StepGame answer (one relation label) and get reward/correct.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": (
                            "One of: left, right, above, below, upper-left, upper-right, "
                            "lower-left, lower-right"
                        ),
                    }
                },
                "required": ["answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_next",
            "description": (
                "Advance the in-session cursor to the next dataset row after the current "
                "one is finished. Use only when env_reset loaded multiple samples "
                "(omit limit=1 or set limit>1). Default episodes use limit=1 — do not call "
                "after env_step; start a new AgentLoop episode with env_reset instead."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


__all__ = ["TOOL_DEFS"]

