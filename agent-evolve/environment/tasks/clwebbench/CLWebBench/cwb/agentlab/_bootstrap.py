"""Local bootstrap helpers for using the sibling AgentLab checkout.

This keeps the v1 baseline platform-native while avoiding edits to the
AgentLab repository itself. The helper adds ``AgentLab/src`` to
``sys.path`` and installs tiny import-time stubs for optional packages
that are absent in the local offline environment.
"""

from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path


_BOOTSTRAPPED = False


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _add_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

    current = os.environ.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if path_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([path_str, *parts])


def _ensure_default_results_dir() -> None:
    os.environ.setdefault("AGENTLAB_EXP_ROOT", str(_repo_root() / ".agentlab_results"))


def _install_slugify_stub() -> None:
    if "slugify" in sys.modules:
        return

    module = types.ModuleType("slugify")

    def slugify(value: object, separator: str = "-", lowercase: bool = True, **_: object) -> str:
        text = str(value)
        if lowercase:
            text = text.lower()
        text = re.sub(r"[^a-z0-9]+", separator, text)
        text = re.sub(rf"{re.escape(separator)}+", separator, text).strip(separator)
        return text or "study"

    module.slugify = slugify
    sys.modules["slugify"] = module


def _install_git_stub() -> None:
    if "git" in sys.modules:
        return

    git_module = types.ModuleType("git")
    config_module = types.ModuleType("git.config")

    class InvalidGitRepositoryError(Exception):
        pass

    class Repo:
        def __init__(self, *_: object, **__: object) -> None:
            raise InvalidGitRepositoryError("GitPython is not installed in this environment.")

    class GitConfigParser:
        def __init__(self, *_: object, **__: object) -> None:
            pass

        def get_value(self, *_: object, **__: object) -> None:
            return None

    git_module.InvalidGitRepositoryError = InvalidGitRepositoryError
    git_module.Repo = Repo
    config_module.GitConfigParser = GitConfigParser

    sys.modules["git"] = git_module
    sys.modules["git.config"] = config_module


def _install_anthropic_stub() -> None:
    if "anthropic" in sys.modules:
        return

    module = types.ModuleType("anthropic")
    types_module = types.ModuleType("anthropic.types")

    class APIError(Exception):
        pass

    class APIStatusError(APIError):
        status_code = None

    class APIConnectionError(APIError):
        pass

    class RateLimitError(APIStatusError):
        status_code = 429

    class Anthropic:
        def __init__(self, *_: object, **__: object) -> None:
            raise RuntimeError("anthropic is not installed in this environment.")

    class AnthropicBedrock(Anthropic):
        pass

    class Completion:  # pragma: no cover - import-time shim only
        pass

    class Message:  # pragma: no cover - import-time shim only
        pass

    module.APIError = APIError
    module.APIStatusError = APIStatusError
    module.APIConnectionError = APIConnectionError
    module.RateLimitError = RateLimitError
    module.Anthropic = Anthropic
    module.AnthropicBedrock = AnthropicBedrock
    types_module.Completion = Completion
    types_module.Message = Message

    sys.modules["anthropic"] = module
    sys.modules["anthropic.types"] = types_module


def _install_litellm_stub() -> None:
    if "litellm" in sys.modules:
        return

    module = types.ModuleType("litellm")

    def completion_cost(*_: object, **__: object) -> float:
        return 0.0

    def get_model_info(*_: object, **__: object) -> dict:
        return {}

    module.completion_cost = completion_cost
    module.get_model_info = get_model_info
    sys.modules["litellm"] = module


def _install_optional_stubs() -> None:
    _install_slugify_stub()
    _install_git_stub()
    _install_anthropic_stub()
    _install_litellm_stub()


def ensure_agentlab_available():
    """Make the sibling AgentLab checkout importable."""

    global _BOOTSTRAPPED
    if _BOOTSTRAPPED and "agentlab" in sys.modules:
        return sys.modules["agentlab"]

    agentlab_src = _repo_root() / "AgentLab" / "src"
    if not agentlab_src.exists():
        raise ImportError(
            f"AgentLab source checkout not found at {agentlab_src}. "
            "Expected repo layout: <root>/AgentLab/src/agentlab."
        )

    _add_sys_path(agentlab_src)
    _ensure_default_results_dir()
    _install_optional_stubs()

    import agentlab  # noqa: F401

    _BOOTSTRAPPED = True
    return sys.modules["agentlab"]
