"""Tool schemas for SWE-Bench (task-isolated).

Exposes ``env_reset``, ``env_step``, and ``env_observe`` to the LLM when
the active task is ``swebench``.
"""
from __future__ import annotations

TOOL_DEFS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": (
                "Initialize a SWE-Bench Docker environment for the given instance. "
                "Returns the problem statement and instance metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["swebench"]},
                    "instance_id": {
                        "type": "string",
                        "description": "SWE-Bench instance ID (e.g. 'django__django-11099').",
                    },
                    "subset": {
                        "type": "string",
                        "enum": ["full", "verified", "lite", "_test"],
                        "description": "SWE-Bench subset. Default: lite.",
                    },
                    "split": {
                        "type": "string",
                        "description": "Dataset split (e.g. 'dev', 'test'). Default: dev.",
                    },
                },
                "required": ["task", "instance_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": (
                "Execute a bash command inside the SWE-Bench Docker container "
                "(working directory: /testbed). "
                "Use command='submit' when you are done to extract the git diff patch and end the episode."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Shell command to run, OR the literal string 'submit' "
                            "to finalize and extract the patch."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_observe",
            "description": "Return the current SWE-Bench instance metadata (problem statement, repo, etc.).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

__all__ = ["TOOL_DEFS"]
