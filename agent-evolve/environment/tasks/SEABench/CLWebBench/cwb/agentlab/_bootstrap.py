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
from functools import cache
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
    # Keep AgentLab outputs under the CWB checkout by default.  ``_repo_root``
    # points at the parent workspace that may contain sibling AgentLab/
    # BrowserGym checkouts; writing results there is brittle under sandboxed
    # or shared desktop layouts.
    os.environ.setdefault(
        "AGENTLAB_EXP_ROOT",
        str(Path(__file__).resolve().parents[2] / ".agentlab_results"),
    )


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


def _install_ipython_stub() -> None:
    if "IPython.display" in sys.modules:
        return

    ipython_module = types.ModuleType("IPython")
    display_module = types.ModuleType("IPython.display")

    def display(*_: object, **__: object) -> None:
        return None

    display_module.display = display
    ipython_module.display = display_module

    sys.modules.setdefault("IPython", ipython_module)
    sys.modules["IPython.display"] = display_module


def _patch_browsergym_env_kwargs() -> None:
    try:
        from browsergym.core.env import BrowserEnv
    except Exception:
        return
    if getattr(BrowserEnv.__init__, "_cwb_accepts_agentlab_kwargs", False):
        return

    original_init = BrowserEnv.__init__

    def __init__(self, *args: object, **kwargs: object) -> None:
        kwargs.pop("use_raw_page_output", None)
        original_init(self, *args, **kwargs)

    __init__._cwb_accepts_agentlab_kwargs = True
    BrowserEnv.__init__ = __init__


def _patch_agentlab_openrouter_pricing() -> None:
    try:
        import requests
        from agentlab.llm import tracking
    except Exception:
        return
    if getattr(tracking.get_pricing_openrouter, "_cwb_tolerates_non_numeric_pricing", False):
        return

    @cache
    def get_pricing_openrouter():
        api_key = os.getenv("OPENROUTER_API_KEY")
        assert api_key, "OpenRouter API key is required"
        response = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        if response.status_code != 200:
            raise ValueError("Failed to get model metadata")

        out = {}
        for model in response.json().get("data", []):
            pricing = {}
            for key, value in (model.get("pricing") or {}).items():
                try:
                    pricing[key] = float(value)
                except (TypeError, ValueError):
                    continue
            out[model["id"]] = pricing
        return out

    get_pricing_openrouter._cwb_tolerates_non_numeric_pricing = True
    tracking.get_pricing_openrouter = get_pricing_openrouter


def _install_optional_stubs() -> None:
    _install_slugify_stub()
    _install_git_stub()
    _install_anthropic_stub()
    _install_litellm_stub()
    _install_ipython_stub()
    _patch_browsergym_env_kwargs()


def ensure_agentlab_available():
    """Make the sibling AgentLab checkout importable."""

    global _BOOTSTRAPPED
    if _BOOTSTRAPPED and "agentlab" in sys.modules:
        return sys.modules["agentlab"]

    agentlab_src = _repo_root() / "AgentLab" / "src"
    if agentlab_src.exists():
        _add_sys_path(agentlab_src)
    _ensure_default_results_dir()
    _install_optional_stubs()

    try:
        import agentlab  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"AgentLab source checkout not found at {agentlab_src}, and no installed "
            "agentlab package is importable. Install AgentLab in the active environment "
            "or create the expected sibling checkout: <root>/AgentLab/src/agentlab."
        ) from exc
    _patch_agentlab_openrouter_pricing()

    _BOOTSTRAPPED = True
    return sys.modules["agentlab"]
