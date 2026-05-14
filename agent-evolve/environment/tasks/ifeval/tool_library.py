"""Tool schema for IFEval — same shape as IFBench's, just renamed task tag."""

from __future__ import annotations


TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": "Initialize an IFEval instruction-following session and return the first prompt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["ifeval"]},
                    "split": {
                        "type": "string",
                        "description": (
                            "Dataset split to iterate. Standard values: train, val, test, full. "
                            "Falls back to the IFEVAL_SPLIT env var override when set."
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
            "description": "Get the current IFEval prompt and the list of instruction IDs that will be checked.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": (
                "SUBMIT an IFEval answer for scoring. This is the ONLY submission "
                "channel — writing the answer as plain chat text WITHOUT calling "
                "env_step yields an automatic score of 0, regardless of answer "
                "quality. You MUST call env_step once per episode to receive any "
                "non-zero reward. The verifier runs IFEval's strict + loose "
                "evaluators (vendored under ifeval_lib) against the `answer` "
                "argument and returns a structured verdict including per-"
                "instruction pass flags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": (
                            "The full final response. Pass ONLY the answer text — no "
                            "preamble, explanation, headers, code fences, or markdown "
                            "decoration. The verifier checks character-level layout "
                            "(newlines, parentheses, punctuation, language) so any extra "
                            "wrapping changes the score. Submitting the empty string "
                            "or skipping this call entirely both yield score 0."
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
            "description": "Return the next IFEval sample after the current one is scored.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


__all__ = ["TOOL_DEFS"]
