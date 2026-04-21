"""Tool schema for CLWebBench."""

from __future__ import annotations


TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": "Initialize a CLWebBench session and return the first task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["clwebbench"]},
                    "env": {"type": "string", "enum": ["shopping", "corpdesk"]},
                    "task_id": {"type": "string"},
                    "seed": {"type": "integer"},
                    "shuffle": {"type": "boolean"},
                    "limit": {"type": "integer"},
                    "reward_mode": {"type": "string", "enum": ["binary", "fractional"]},
                    "clwebbench_root": {"type": "string"},
                },
                "required": ["task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_observe",
            "description": "Get the current CLWebBench task instruction and action format.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": "Submit a CLWebBench state/action JSON string and get reward/correct.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "JSON object. For shopping, include items/coupon_ids/etc. For corpdesk, include event_log/records/etc.",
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
            "description": "Return the next CLWebBench task after the current one is scored.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


__all__ = ["TOOL_DEFS"]
