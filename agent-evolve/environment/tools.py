"""Environment runtime and tool handlers."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from environment.tool_library import COMMON_TOOL_DEFS
from environment.tasks import TaskEnvironmentRegistry
from environment.tasks.stepgame.tool_library import TOOL_DEFS as STEPGAME_TOOL_DEFS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class EnvironmentPermissions:
    """Permission controls for environment runtime."""

    allow_bash: bool = True
    allow_read: bool = True
    allow_write: bool = True
    allow_edit: bool = True


@dataclass
class EnvironmentConfig:
    """Runtime configuration for tool execution."""

    workspace_root: Path = PROJECT_ROOT
    shell_timeout_s: int = 120
    output_limit_chars: int = 50_000
    blocked_shell_substrings: list[str] = field(
        default_factory=lambda: ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    )
    permissions: EnvironmentPermissions = field(default_factory=EnvironmentPermissions)


class EnvironmentRuntime:
    """Encapsulates executable environment and tool permission policy."""

    def __init__(self, config: EnvironmentConfig | None = None, *, active_task: str | None = None):
        self.config = config or EnvironmentConfig()
        self.task_registry = TaskEnvironmentRegistry()
        self.active_task = active_task

    @property
    def tool_defs(self) -> list[dict]:
        # Preference A: only inject tools for the active task.
        if self.active_task == "stepgame":
            return COMMON_TOOL_DEFS + STEPGAME_TOOL_DEFS
        return COMMON_TOOL_DEFS

    def _safe_path(self, p: str) -> Path:
        path = (self.config.workspace_root / p).resolve()
        if not path.is_relative_to(self.config.workspace_root):
            raise ValueError(f"Path escapes workspace: {p}")
        return path

    def run_bash(self, command: str) -> str:
        if not self.config.permissions.allow_bash:
            return "Error: bash tool disabled by environment policy"
        if any(b in command for b in self.config.blocked_shell_substrings):
            return "Error: Dangerous command blocked"
        try:
            r = subprocess.run(
                command,
                shell=True,
                cwd=self.config.workspace_root,
                capture_output=True,
                text=True,
                timeout=self.config.shell_timeout_s,
            )
            out = (r.stdout + r.stderr).strip()
            return out[: self.config.output_limit_chars] if out else "(no output)"
        except subprocess.TimeoutExpired:
            return f"Error: Timeout ({self.config.shell_timeout_s}s)"

    def run_read(self, path: str, limit: int | None = None) -> str:
        if not self.config.permissions.allow_read:
            return "Error: read_file tool disabled by environment policy"
        try:
            lines = self._safe_path(path).read_text().splitlines()
            if limit and limit < len(lines):
                lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
            return "\n".join(lines)[: self.config.output_limit_chars]
        except Exception as e:
            return f"Error: {e}"

    def run_write(self, path: str, content: str) -> str:
        if not self.config.permissions.allow_write:
            return "Error: write_file tool disabled by environment policy"
        try:
            fp = self._safe_path(path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
            return f"Wrote {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error: {e}"

    def run_edit(self, path: str, old_text: str, new_text: str) -> str:
        if not self.config.permissions.allow_edit:
            return "Error: edit_file tool disabled by environment policy"
        try:
            fp = self._safe_path(path)
            content = fp.read_text()
            if old_text not in content:
                return f"Error: Text not found in {path}"
            fp.write_text(content.replace(old_text, new_text, 1))
            return f"Edited {path}"
        except Exception as e:
            return f"Error: {e}"

    def dispatch(self, name: str, arguments: dict) -> str:
        handlers = {
            "bash": lambda **kw: self.run_bash(kw["command"]),
            "read_file": lambda **kw: self.run_read(kw["path"], kw.get("limit")),
            "write_file": lambda **kw: self.run_write(kw["path"], kw["content"]),
            "edit_file": lambda **kw: self.run_edit(kw["path"], kw["old_text"], kw["new_text"]),
            "env_reset": lambda **kw: json.dumps(
                self.task_registry.reset(
                    kw["task"],
                    split=kw["split"],
                    seed=kw.get("seed"),
                    shuffle=kw.get("shuffle", True),
                    limit=kw.get("limit"),
                ),
                ensure_ascii=False,
            ),
            "env_observe": lambda **kw: json.dumps(self.task_registry.observe(), ensure_ascii=False),
            "env_step": lambda **kw: json.dumps(
                self.task_registry.step(answer=kw["answer"]),
                ensure_ascii=False,
            ),
            "env_next": lambda **kw: json.dumps(self.task_registry.next_sample(), ensure_ascii=False),
            # backward-compatible aliases
            "stepgame_reset": lambda **kw: json.dumps(
                self.task_registry.reset(
                    "stepgame",
                    split=kw["split"],
                    seed=kw.get("seed"),
                    shuffle=kw.get("shuffle", True),
                    limit=kw.get("limit"),
                ),
                ensure_ascii=False,
            ),
            "stepgame_observe": lambda **kw: json.dumps(self.task_registry.observe(), ensure_ascii=False),
            "stepgame_step": lambda **kw: json.dumps(
                self.task_registry.step(answer=kw["answer"]),
                ensure_ascii=False,
            ),
            "stepgame_next": lambda **kw: json.dumps(self.task_registry.next_sample(), ensure_ascii=False),
        }
        handler = handlers.get(name)
        if not handler:
            return f"Error: Unknown tool '{name}'"
        try:
            return handler(**arguments)
        except Exception as e:
            return f"Error: {e}"


_DEFAULT_RUNTIME = EnvironmentRuntime()


def run_bash(command: str) -> str:
    return _DEFAULT_RUNTIME.run_bash(command)


def run_read(path: str, limit: int | None = None) -> str:
    return _DEFAULT_RUNTIME.run_read(path, limit)


def run_write(path: str, content: str) -> str:
    return _DEFAULT_RUNTIME.run_write(path, content)


def run_edit(path: str, old_text: str, new_text: str) -> str:
    return _DEFAULT_RUNTIME.run_edit(path, old_text, new_text)


__all__ = [
    "COMMON_TOOL_DEFS",
    "EnvironmentConfig",
    "EnvironmentPermissions",
    "EnvironmentRuntime",
    "run_bash",
    "run_read",
    "run_write",
    "run_edit",
]

