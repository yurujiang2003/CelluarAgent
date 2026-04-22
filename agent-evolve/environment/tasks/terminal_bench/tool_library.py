"""Tool schemas for terminal-bench (task-isolated).

Exposes ``env_reset``, ``env_step``, ``env_observe`` to the LLM when the
active task is ``terminal_bench``.
"""
from __future__ import annotations

TOOL_DEFS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": (
                "Initialize a terminal-bench docker-compose environment for the given task. "
                "Returns the task instruction and metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "enum": ["terminal_bench"]},
                    "task_id": {
                        "type": "string",
                        "description": "Terminal-bench task id (e.g. 'hello-world').",
                    },
                    "subset": {
                        "type": "string",
                        "description": "Subset identifier (currently 'core-v0.1.1').",
                    },
                },
                "required": ["task", "task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": (
                "Execute a bash command inside the terminal-bench client container "
                "(working directory: /app). "
                "Use command='submit' when done to run /tests/run-tests.sh and end the episode."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Shell command to run in the client container, OR the literal "
                            "string 'submit' to run the test script and finalize the episode."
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
            "description": (
                "Return the current terminal-bench task metadata (instruction, difficulty, tags, "
                "timeouts, test_dir)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

__all__ = ["TOOL_DEFS"]
