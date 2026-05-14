"""Tool schemas for the AlpacaEval task variants.

We register the SAME tool defs under two task names so an agent that
calls ``env_reset(task='alpaca_eval')`` and one that calls
``env_reset(task='alpaca_eval_2')`` see the same tool surface — the
only difference between the two variants is which reference set the
env loads under the hood.
"""
from __future__ import annotations


def _tool_defs_for(task_name: str) -> list[dict]:
    nice_name = "AlpacaEval 2.0" if task_name == "alpaca_eval_2" else "AlpacaEval 1.0"
    return [
        {
            "type": "function",
            "function": {
                "name": "env_reset",
                "description": (
                    f"Initialize an {nice_name} head-to-head session and return the first prompt."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "enum": [task_name]},
                        "split": {
                            "type": "string",
                            "description": (
                                "Dataset split to iterate. Standard values: train, val, test, full. "
                                "Falls back to the ALPACAEVAL_SPLIT env var override when set."
                            ),
                        },
                        "seed": {"type": "integer"},
                        "shuffle": {
                            "type": "boolean",
                            "description": (
                                "Shuffle samples before iteration. Defaults to false because the "
                                "preparation script writes rows in a deterministic order."
                            ),
                        },
                        "limit": {"type": "integer"},
                        "dataset": {
                            "type": "string",
                            "description": "HuggingFace dataset ID (advisory; we always read the local JSONL).",
                        },
                        "local_dataset": {
                            "type": "string",
                            "description": "Override the on-disk dataset directory.",
                        },
                    },
                    "required": ["task"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "env_observe",
                "description": (
                    f"Get the current {nice_name} instruction (the user prompt to be answered)."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "env_step",
                "description": (
                    f"SUBMIT an {nice_name} answer for judging. This is the ONLY "
                    "submission channel — writing the answer as plain chat text "
                    "WITHOUT calling env_step yields an automatic LOSS (score 0), "
                    "regardless of answer quality. The judge LLM compares the "
                    "`answer` argument against a precomputed reference reply and "
                    "returns a structured verdict (win=1.0 / lose=0.0)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {
                            "type": "string",
                            "description": (
                                "Your full natural-language reply to the instruction. "
                                "Pass the body of the response only — no role tags, "
                                "no JSON wrapping, no meta commentary about being "
                                "judged. Empty string yields an automatic loss."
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
                "description": f"Return the next {nice_name} sample after the current one is judged.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


TOOL_DEFS_V1 = _tool_defs_for("alpaca_eval")
TOOL_DEFS_V2 = _tool_defs_for("alpaca_eval_2")


__all__ = ["TOOL_DEFS_V1", "TOOL_DEFS_V2"]
