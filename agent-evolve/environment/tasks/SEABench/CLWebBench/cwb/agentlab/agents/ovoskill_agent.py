"""OvOSkills / CelluarAgent adapter for BrowserGym + AgentLab.

This module keeps CWB on the AgentLab execution path while letting the
CelluarAgent OvOSkills runtime provide the policy prompt and skill library.
AgentLab calls ``get_action`` once per BrowserGym step, so the adapter exposes a
single ``browser_action`` tool and returns that tool's action argument.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import bgym
from browsergym.experiments.agent import Agent, AgentInfo

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.benchmark import DEFAULT_ACTION_SET_ARGS
from cwb.agentlab.agents.minimal_agent import (
    DEFAULT_MODEL_KEY,
    build_history_lines,
    compact_observation,
    parse_code_block_action,
)

ensure_agentlab_available()

from agentlab.agents.agent_args import AgentArgs
from agentlab.llm.tracking import cost_tracker_decorator


BROWSER_ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "browser_action",
        "description": "Return exactly one BrowserGym action for the current page.",
        "parameters": {
            "type": "object",
            "properties": {
                "think": {
                    "type": "string",
                    "description": "Brief private reasoning grounded in the current observation.",
                },
                "action": {
                    "type": "string",
                    "description": "Exactly one BrowserGym action call, e.g. click('42') or submit('done').",
                },
            },
            "required": ["think", "action"],
        },
    },
}

LOAD_SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Load the full markdown body for one OvOSkills skill by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}

_BROWSERGYM_ACTION_NAMES = {
    "noop",
    "scroll",
    "fill",
    "select_option",
    "click",
    "dblclick",
    "hover",
    "press",
    "focus",
    "clear",
    "drag_and_drop",
    "upload_file",
    "go_back",
    "go_forward",
    "goto",
    "tab_close",
    "tab_focus",
    "new_tab",
    "report_infeasible",
    "submit",
}


def _is_browsergym_action(action: str) -> bool:
    match = re.match(r"^\s*([a-z_][a-z0-9_]*)\s*\(", action)
    return bool(match and match.group(1) in _BROWSERGYM_ACTION_NAMES)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _candidate_celluar_roots() -> list[Path]:
    configured = [
        os.getenv("CELLUAR_AGENT_ROOT"),
        os.getenv("CELLULAR_AGENT_ROOT"),
        os.getenv("OVOSKILL_ROOT"),
    ]
    roots = [Path(item).expanduser() for item in configured if item]
    vendored_root = next(
        (parent for parent in Path(__file__).resolve().parents if parent.name == "agent-evolve"),
        None,
    )
    if vendored_root is not None:
        roots.append(vendored_root)
    desktop_parent = _repo_root().parent
    roots.extend(
        [
            desktop_parent / "CelluarAgent" / "agent-evolve",
            desktop_parent / "CellularAgent" / "agent-evolve",
        ]
    )
    return roots


def _resolve_celluar_agent_root(root: str | Path | None = None) -> Path:
    candidates = [Path(root).expanduser()] if root else _candidate_celluar_roots()
    for candidate in candidates:
        if candidate.name != "agent-evolve":
            candidate = candidate / "agent-evolve"
        if (candidate / "agent" / "skills.py").exists() and (candidate / "skills").exists():
            return candidate.resolve()
    searched = ", ".join(str(path) for path in candidates)
    raise ImportError(
        "Could not find CelluarAgent's agent-evolve runtime. "
        "Set CELLUAR_AGENT_ROOT=/path/to/CelluarAgent or CELLULAR_AGENT_ROOT. "
        f"Searched: {searched}"
    )


def _add_pythonpath(path: Path) -> None:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    current = os.environ.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if path_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([path_str, *parts])


def _model_id_from_key(model_key: str) -> str:
    prefix = "openrouter/"
    return model_key[len(prefix) :] if model_key.startswith(prefix) else model_key


def configure_openrouter_environment(model_key: str) -> None:
    """Map SeaBench's OpenRouter env vars onto CelluarAgent's OpenAI provider."""

    os.environ.setdefault("LLM_PROVIDER", "openai")
    os.environ.setdefault("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    os.environ["MODEL_ID"] = _model_id_from_key(model_key)


def _normalise_enabled_organs(enabled_organs: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(enabled_organs, str):
        values = enabled_organs.split(",")
    else:
        values = list(enabled_organs)
    return tuple(value.strip().lower() for value in values if value and value.strip())


def _resolve_cognitive_config(
    cognitive_mode: str,
    enabled_organs: str | tuple[str, ...] | list[str],
    root: str | Path | None = None,
):
    _add_pythonpath(_resolve_celluar_agent_root(root))

    from agent.cognitive_config import (
        ALLOWED_MODES,
        MODE_NO_SWDV,
        MODE_PARTIAL_SWDV,
        CognitiveConfig,
    )

    mode = (cognitive_mode or "swdv").strip().lower()
    if mode not in ALLOWED_MODES:
        raise ValueError(f"Unknown cognitive_mode={cognitive_mode!r}; expected one of {ALLOWED_MODES}.")
    if mode == MODE_NO_SWDV:
        return CognitiveConfig.no_swdv()
    if mode == MODE_PARTIAL_SWDV:
        organs = _normalise_enabled_organs(enabled_organs)
        return CognitiveConfig.swdv_partial(organs)
    return CognitiveConfig.default()


def build_ovoskill_step_prompt(obs: dict, history: list[dict], action_description: str) -> str:
    return f"""You are operating a BrowserGym web task one step at a time.

Goal:
{obs["goal_text"]}

Current page:
- URL: {obs["url"]}
- Title: {obs["title"]}

Last environment feedback:
- last_action: {obs["last_action"] or "None"}
- last_action_error: {obs["last_action_error"] or "None"}

Recent compact history:
{build_history_lines(history)}

Action space:
{action_description}

Rules:
- Use CelluarAgent/OvOSkills guidance and load relevant skills when useful.
- Ground every action in the CURRENT page state below.
- If the page changed or the last action errored, discard stale element ids.
- Call browser_action exactly once when you are ready to act.
- The browser_action.action value must be exactly one valid BrowserGym action call.
- Call submit when you have finished the whole task.

Current AXTree:
{obs["axtree_txt"]}

Current pruned HTML:
{obs["pruned_html"]}
"""


def parse_ovoskill_text_action(content: str) -> tuple[str, str]:
    """Recover BrowserGym actions from text emitted by weak tool-call adapters."""

    try:
        action, think = parse_code_block_action(content)
        if _is_browsergym_action(action):
            return action, think
    except Exception:
        pass

    plain_actions = re.findall(
        r"(?:^|\n)\s*action\s*:\s*\n?\s*([a-z_][a-z0-9_]*\s*\([^\n]*\))",
        content,
        flags=re.IGNORECASE,
    )
    for action in reversed(plain_actions):
        if _is_browsergym_action(action):
            return action.strip(), content

    decoder = json.JSONDecoder()
    markers = list(re.finditer(r'"arguments"\s*:\s*', content))
    for marker in reversed(markers):
        try:
            args, _ = decoder.raw_decode(content[marker.end() :].lstrip())
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(args, dict):
            continue

        think = str(args.get("think") or content)
        action = str(args.get("action") or "").strip()
        if action and _is_browsergym_action(action):
            return action, think

        bid = str(args.get("bid") or "").strip()
        if bid:
            if "options" in args:
                action = f"select_option({bid!r}, {args['options']!r})"
            elif "key_comb" in args or "key" in args:
                key = str(args.get("key_comb") or args.get("key"))
                action = f"press({bid!r}, {key!r})"
            elif "value" in args or "text" in args:
                value = str(args.get("value") or args.get("text") or "")
                action = f"fill({bid!r}, {value!r})"
            else:
                action = f"click({bid!r})"
            return action, think

        if "delta_x" in args or "delta_y" in args:
            delta_x = float(args.get("delta_x") or 0)
            delta_y = float(args.get("delta_y") or 0)
            return f"scroll({delta_x}, {delta_y})", think
        if args.get("url"):
            return f"goto({str(args['url'])!r})", think

    raise ValueError("No BrowserGym action found in model text.")


@dataclass
class CWBOvOSkillAgentArgs(AgentArgs):
    agent_name: str | None = None
    model_key: str = DEFAULT_MODEL_KEY
    celluar_agent_root: str | None = None
    skills_dir: str | None = None
    max_tool_turns: int = 4
    history_window: int = 6
    cognitive_mode: str = "swdv"
    enabled_organs: str = "sense,world_model,decide,value"
    action_set_args: bgym.HighLevelActionSetArgs | None = None

    def __post_init__(self):
        if self.action_set_args is None:
            self.action_set_args = copy.deepcopy(DEFAULT_ACTION_SET_ARGS)
        if self.agent_name is None:
            model_name = _model_id_from_key(self.model_key).replace("/", "_")
            self.agent_name = f"{self.__class__.__name__}-{model_name}"

    def set_benchmark(self, benchmark: "bgym.Benchmark", demo_mode: bool):
        self.action_set_args = copy.deepcopy(benchmark.high_level_action_set_args)
        if demo_mode:
            self.action_set_args.demo_mode = "all_blue"

    def set_reproducibility_mode(self):
        pass

    def prepare(self):
        return None

    def close(self):
        return None

    def make_agent(self) -> bgym.Agent:
        root = _resolve_celluar_agent_root(self.celluar_agent_root)
        _add_pythonpath(root)
        configure_openrouter_environment(self.model_key)
        cognitive_config = _resolve_cognitive_config(self.cognitive_mode, self.enabled_organs, root)
        skills_dir = Path(self.skills_dir).expanduser().resolve() if self.skills_dir else root / "skills"

        return CWBOvOSkillAgent(
            model_id=_model_id_from_key(self.model_key),
            celluar_agent_root=root,
            skills_dir=skills_dir,
            action_set_args=copy.deepcopy(self.action_set_args),
            max_tool_turns=self.max_tool_turns,
            history_window=self.history_window,
            cognitive_config=cognitive_config,
        )


class CWBOvOSkillAgent(Agent):
    def __init__(
        self,
        *,
        model_id: str,
        celluar_agent_root: Path,
        skills_dir: Path,
        action_set_args: bgym.HighLevelActionSetArgs,
        max_tool_turns: int,
        history_window: int,
        cognitive_config: Any,
    ):
        from agent.llm_provider import ChatCompletionParams, get_llm_provider
        from agent.skills import SkillLoader

        self.model_id = model_id
        self.celluar_agent_root = celluar_agent_root
        self.skills_dir = skills_dir
        self.cognitive_config = cognitive_config
        self.action_set_args = copy.deepcopy(action_set_args)
        self.action_set = self.action_set_args.make_action_set()
        self.max_tool_turns = max_tool_turns
        self.history_window = history_window
        self.loader = SkillLoader(
            skills_dir=skills_dir,
            cognitive_config=cognitive_config,
        )
        self.provider = get_llm_provider("openai")
        self._chat_params_cls = ChatCompletionParams
        self.system_prompt = self._build_system_prompt()
        self.reset(seed=None)

    def reset(self, seed=None):
        self.seed = seed
        self.history: list[dict] = []
        self.previous_action: str | None = None
        self.previous_signature: tuple[str, str] | None = None

    def obs_preprocessor(self, obs: dict) -> dict:
        processed = super().obs_preprocessor(obs)
        return compact_observation(processed)

    def _build_system_prompt(self) -> str:
        from agent.cognitive_config import MODE_FULL_SWDV, MODE_NO_SWDV, MODE_PARTIAL_SWDV
        from agent.loop import _NO_SWDV_BASE_PROMPT, _build_partial_swdv_soul

        if self.cognitive_config.mode == MODE_FULL_SWDV and self.cognitive_config.use_soul:
            soul_path = self.celluar_agent_root / "agent" / "soul.md"
            soul_text = soul_path.read_text() if soul_path.exists() else ""
        elif self.cognitive_config.mode == MODE_PARTIAL_SWDV and self.cognitive_config.use_soul:
            soul_text = _build_partial_swdv_soul(self.cognitive_config.enabled_organs)
        elif self.cognitive_config.mode == MODE_NO_SWDV or not self.cognitive_config.use_soul:
            soul_text = _NO_SWDV_BASE_PROMPT
        else:
            soul_text = ""
        skill_label = (
            "Available skills"
            if self.cognitive_config.use_cognitive_skills
            else "Available learned skills"
        )
        return (
            f"{soul_text}\n\n"
            f"{skill_label}:\n{self.loader.get_descriptions()}\n\n"
            "You are being used through AgentLab and BrowserGym. Each turn must end "
            "with one browser_action tool call, unless you first need to load a skill."
        )

    def _page_signature(self, obs: dict) -> tuple[str, str]:
        return (obs.get("url", ""), obs.get("title", ""))

    def _update_history_from_feedback(self, obs: dict) -> None:
        if self.previous_action is None:
            return
        current_signature = self._page_signature(obs)
        self.history.append(
            {
                "action": self.previous_action,
                "errored": bool(obs.get("last_action_error")),
                "error": obs.get("last_action_error", ""),
                "page_changed": current_signature != self.previous_signature,
            }
        )
        self.history = self.history[-self.history_window :]

    def _finalize_step(self, action: str, obs: dict) -> None:
        self.previous_action = action
        self.previous_signature = self._page_signature(obs)

    def _dispatch_tool(self, name: str, arguments: dict) -> str:
        if name != "load_skill":
            return f"Error: Unknown tool '{name}'"
        try:
            return self.loader.get_content(arguments["name"])
        except Exception as exc:
            return f"Error: {exc}"

    def _fallback_action(self, reason: str) -> str:
        reason = reason.replace('"', "'")[:200]
        return f'report_infeasible("OvOSkills adapter could not produce an action: {reason}")'

    @cost_tracker_decorator
    def get_action(self, obs: Any) -> tuple[str, dict]:
        self._update_history_from_feedback(obs)

        user_prompt = build_ovoskill_step_prompt(
            obs=obs,
            history=self.history,
            action_description=self.action_set.describe(with_long_description=False),
        )
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        tools = [LOAD_SKILL_TOOL, BROWSER_ACTION_TOOL]
        n_calls = 0
        think = ""
        action: str | None = None
        error: str | None = None

        for _ in range(self.max_tool_turns):
            n_calls += 1
            resp = self.provider.chat_completions_create(
                self._chat_params_cls(
                    model=self.model_id,
                    messages=messages,
                    tools=tools,
                    max_tokens=8000,
                )
            )
            msg = resp.message
            if not msg.tool_calls:
                try:
                    action, think = parse_ovoskill_text_action(msg.content or "")
                    break
                except Exception as exc:
                    error = f"no browser_action tool call ({exc})"
                    messages.append({"role": "assistant", "content": msg.content or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Call browser_action exactly once with one valid BrowserGym action.",
                        }
                    )
                    continue

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_json},
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            handled_action = False
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.arguments_json or "{}")
                except json.JSONDecodeError:
                    args = {}
                if tc.name == "browser_action":
                    action = str(args.get("action") or "").strip()
                    think = str(args.get("think") or msg.content or "")
                    handled_action = True
                    break
                result = self._dispatch_tool(tc.name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            if handled_action:
                break

        if not action:
            action = self._fallback_action(error or "max tool turns reached")
            busted_retry = 1
        else:
            busted_retry = 0

        self._finalize_step(action, obs)
        stats = {
            "n_api_calls": n_calls,
            "n_retry": 0,
            "busted_retry": busted_retry,
            "prompt_length": len(messages),
            "response_length": len(think or ""),
        }
        return (
            action,
            AgentInfo(
                think=think or error,
                chat_messages=messages,
                stats=stats,
                extra_info={
                    "model_id": self.model_id,
                    "celluar_agent_root": str(self.celluar_agent_root),
                    "agent_args": asdict(
                        CWBOvOSkillAgentArgs(
                            model_key=f"openrouter/{self.model_id}",
                            celluar_agent_root=str(self.celluar_agent_root),
                            skills_dir=str(self.skills_dir),
                            max_tool_turns=self.max_tool_turns,
                            history_window=self.history_window,
                            cognitive_mode=self.cognitive_config.mode,
                            enabled_organs=",".join(self.cognitive_config.enabled_organs),
                            action_set_args=self.action_set_args,
                        )
                    ),
                },
            ),
        )
