"""OpenAI tool definitions (function calling schema)."""

from __future__ import annotations


TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "Load specialized knowledge by name. Returns the full skill body.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Skill name to load"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return stdout+stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "integer", "description": "Max lines to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file (creates parent dirs).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace the first occurrence of old_text with new_text in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    # ---------------------------------------------------------------------
    # Generic task-environment tools
    # ---------------------------------------------------------------------
    {
        "type": "function",
        "function": {
            "name": "env_reset",
            "description": (
                "Initialize a task environment session and return its first observation. "
                "Use `task='stepgame'` for the current dataset adapter."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Task adapter name, e.g. stepgame.",
                        "enum": ["stepgame"],
                    },
                    "split": {
                        "type": "string",
                        "description": "Dataset split: train | validation | test",
                        "enum": ["train", "validation", "test"],
                    },
                    "seed": {"type": "integer", "description": "Random seed for shuffling (optional)."},
                    "shuffle": {"type": "boolean", "description": "Shuffle sample order (default true)."},
                    "limit": {
                        "type": "integer",
                        "description": "Optional max number of samples to load (for quick demos).",
                    },
                },
                "required": ["task", "split"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_observe",
            "description": "Get current observation from active task environment.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "env_step",
            "description": (
                "Submit an action payload to active task environment. "
                "For stepgame use the `answer` field."
            ),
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
            "description": "Advance active task environment cursor and return next observation.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    # Backward-compatible aliases for existing prompts/scripts.
    {
        "type": "function",
        "function": {
            "name": "stepgame_reset",
            "description": "Alias of env_reset(task='stepgame', ...).",
            "parameters": {
                "type": "object",
                "properties": {
                    "split": {"type": "string", "enum": ["train", "validation", "test"]},
                    "seed": {"type": "integer"},
                    "shuffle": {"type": "boolean"},
                    "limit": {"type": "integer"},
                },
                "required": ["split"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stepgame_observe",
            "description": "Alias of env_observe() for stepgame.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stepgame_step",
            "description": "Alias of env_step(answer=...) for stepgame.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stepgame_next",
            "description": "Alias of env_next() for stepgame.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


__all__ = ["TOOL_DEFS"]

