"""Tool schema for Omni-MATH."""

from __future__ import annotations


TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": "Initialize an Omni-MATH session and return the first problem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["omni_math"]},
                    "split": {"type": "string"},
                    "seed": {"type": "integer"},
                    "shuffle": {"type": "boolean"},
                    "limit": {"type": "integer"},
                    "dataset": {"type": "string"},
                    "local_dataset": {"type": "string"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_observe",
            "description": "Get current Omni-MATH problem.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": "Submit the final Omni-MATH answer and get reward/correct.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Final mathematical answer. The evaluator also accepts boxed answers.",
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
            "description": "Return the next Omni-MATH sample after the current one is scored.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


__all__ = ["TOOL_DEFS"]
