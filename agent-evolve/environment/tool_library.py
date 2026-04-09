"""Common (task-agnostic) tool definitions (function calling schema).

Task-specific tool schemas live under `environment/tasks/<task>/tool_library.py`.

Only `load_skill` is included by default.  Host-side tools (bash, read_file,
write_file, edit_file) are disabled for safety — each task environment should
expose its own interaction tools (e.g. env_step for Docker-based execution).
The dispatch handlers in `tools.py` still exist so tasks that explicitly
include these tools in their own TOOL_DEFS will work.
"""

from __future__ import annotations


COMMON_TOOL_DEFS = [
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
    # Host-side tools disabled by default for safety.
    # Task environments provide their own interaction tools (e.g. env_step).
    # Uncomment or add to a task's tool_library.py if needed.
    #
    # {"type": "function", "function": {"name": "bash", ...}},
    # {"type": "function", "function": {"name": "read_file", ...}},
    # {"type": "function", "function": {"name": "write_file", ...}},
    # {"type": "function", "function": {"name": "edit_file", ...}},
]


__all__ = ["COMMON_TOOL_DEFS"]
