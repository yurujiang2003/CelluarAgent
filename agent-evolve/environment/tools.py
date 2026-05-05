"""Environment runtime and tool handlers.

``EnvironmentRuntime`` merges common (task-agnostic) tools with the active
task's tool schemas obtained from the registry — no per-task imports or
if-else branches needed here.

Host-side tools (bash, read_file, write_file, edit_file) are **not** exposed
by default.  Each task environment provides its own interaction tools
(e.g. ``env_step`` for Docker-based execution).  The dispatch table still
routes these names so that a task package can opt-in by including them in
its own ``TOOL_DEFS``.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from environment.tool_library import COMMON_TOOL_DEFS
from environment.tasks.registry import get_default_registry, TaskEnvironmentRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class EnvironmentConfig:
    """Runtime configuration for tool execution."""

    workspace_root: Path = PROJECT_ROOT
    shell_timeout_s: int = 120
    output_limit_chars: int = 50_000
    blocked_shell_substrings: list[str] = field(
        default_factory=lambda: ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    )


class EnvironmentRuntime:
    """Encapsulates executable environment and tool permission policy.

    Tool schemas for the active task are looked up via a per-runtime
    ``TaskEnvironmentRegistry`` — no hardcoded per-task logic.

    Thread safety: each ``EnvironmentRuntime`` owns its own registry
    instance by default. The registry holds mutable per-task state
    (``_instances`` cache + ``_active_task``) that must NOT be shared
    across concurrent workers — sharing causes thread A's ``env_reset``
    to clobber thread B's in-flight ``ComposeSession.prefix`` etc. The
    process-wide singleton from ``get_default_registry()`` is reserved
    for callers that explicitly opt-in to a shared registry.
    """

    def __init__(
        self,
        config: EnvironmentConfig | None = None,
        *,
        active_task: str | None = None,
        task_registry: TaskEnvironmentRegistry | None = None,
    ):
        self.config = config or EnvironmentConfig()
        # Default: fresh registry per runtime (race-safe under threads).
        # Pass an explicit ``task_registry`` to share with another runtime,
        # or call ``get_default_registry()`` for the legacy singleton.
        self.task_registry: TaskEnvironmentRegistry = (
            task_registry if task_registry is not None else TaskEnvironmentRegistry()
        )
        self.active_task = active_task

    @property
    def tool_defs(self) -> list[dict]:
        return COMMON_TOOL_DEFS + self.task_registry.tool_defs_for(self.active_task)

    # ------------------------------------------------------------------
    # Host-side tool implementations (only reachable if a task explicitly
    # includes bash / read_file / write_file / edit_file in its TOOL_DEFS).
    # ------------------------------------------------------------------

    def _safe_path(self, p: str) -> Path:
        path = (self.config.workspace_root / p).resolve()
        if not path.is_relative_to(self.config.workspace_root):
            raise ValueError(f"Path escapes workspace: {p}")
        return path

    def _run_bash(self, command: str) -> str:
        if any(b in command for b in self.config.blocked_shell_substrings):
            return "Error: Dangerous command blocked"
        try:
            r = subprocess.run(
                command, shell=True, cwd=self.config.workspace_root,
                capture_output=True, text=True, timeout=self.config.shell_timeout_s,
            )
            out = (r.stdout + r.stderr).strip()
            return out[: self.config.output_limit_chars] if out else "(no output)"
        except subprocess.TimeoutExpired:
            return f"Error: Timeout ({self.config.shell_timeout_s}s)"

    def _run_read(self, path: str, limit: int | None = None) -> str:
        try:
            lines = self._safe_path(path).read_text().splitlines()
            if limit and limit < len(lines):
                lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
            return "\n".join(lines)[: self.config.output_limit_chars]
        except Exception as e:
            return f"Error: {e}"

    def _run_write(self, path: str, content: str) -> str:
        try:
            fp = self._safe_path(path)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
            return f"Wrote {len(content)} bytes to {path}"
        except Exception as e:
            return f"Error: {e}"

    def _run_edit(self, path: str, old_text: str, new_text: str) -> str:
        try:
            fp = self._safe_path(path)
            content = fp.read_text()
            if old_text not in content:
                return f"Error: Text not found in {path}"
            fp.write_text(content.replace(old_text, new_text, 1))
            return f"Edited {path}"
        except Exception as e:
            return f"Error: {e}"

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, name: str, arguments: dict) -> str:
        """Route a tool call to the appropriate handler.

        Generic ``env_*`` tools are forwarded to the task registry.
        Host-side tools (bash, read/write/edit) are kept in the dispatch
        table so task packages that opt-in can still use them.
        """
        handlers = {
            "bash": lambda **kw: self._run_bash(kw["command"]),
            "read_file": lambda **kw: self._run_read(kw["path"], kw.get("limit")),
            "write_file": lambda **kw: self._run_write(kw["path"], kw["content"]),
            "edit_file": lambda **kw: self._run_edit(kw["path"], kw["old_text"], kw["new_text"]),
            "env_reset": lambda **kw: json.dumps(self.task_registry.reset(**kw), ensure_ascii=False),
            "env_observe": lambda **kw: json.dumps(self.task_registry.observe(), ensure_ascii=False),
            "env_step": lambda **kw: json.dumps(self.task_registry.step(**kw), ensure_ascii=False),
            "env_next": lambda **kw: json.dumps(self.task_registry.next_sample(), ensure_ascii=False),
        }
        handler = handlers.get(name)
        if not handler:
            return f"Error: Unknown tool '{name}'"
        try:
            return handler(**arguments)
        except Exception as e:
            return f"Error: {e}"


__all__ = [
    "EnvironmentConfig",
    "EnvironmentRuntime",
]
