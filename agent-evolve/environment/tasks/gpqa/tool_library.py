"""Tool schema for GPQA."""

from __future__ import annotations


TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": "Initialize a GPQA multiple-choice QA session and return first observation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["gpqa"]},
                    "split": {"type": "string"},
                    "seed": {"type": "integer"},
                    "shuffle": {"type": "boolean"},
                    "limit": {"type": "integer"},
                    "dataset": {"type": "string"},
                    "config": {"type": "string"},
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
            "description": "Get current GPQA question and answer choices.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": "Submit a GPQA answer and get reward/correct.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Answer label A/B/C/D, option text, or final answer text.",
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
            "description": "Return the next GPQA sample after the current one is scored.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


__all__ = ["TOOL_DEFS"]
