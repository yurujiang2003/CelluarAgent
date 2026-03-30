"""Task environment adapters.

Public API for external code (main.py, etc.):
    - TaskEnvironment      — abstract base class
    - TaskEnvironmentRegistry / get_default_registry  — registration & routing
    - RuntimeTaskHandler / resolve_runtime_task  — auto-run hooks
"""
from .base import TaskEnvironment
from .registry import TaskEnvironmentRegistry, get_default_registry
from .runtime import RuntimeTaskHandler, resolve_runtime_task

__all__ = [
    "TaskEnvironment",
    "TaskEnvironmentRegistry",
    "get_default_registry",
    "RuntimeTaskHandler",
    "resolve_runtime_task",
]
