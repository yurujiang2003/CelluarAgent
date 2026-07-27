"""Minimal CWB baseline agents compatible with BrowserGym and AgentLab."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import bgym
from browsergym.experiments.agent import Agent, AgentInfo

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.benchmark import DEFAULT_ACTION_SET_ARGS

ensure_agentlab_available()

from agentlab.agents.agent_args import AgentArgs
from agentlab.llm.base_api import AbstractChatModel, BaseModelArgs
from agentlab.llm.chat_api import OpenRouterModelArgs
from agentlab.llm.llm_configs import CHAT_MODEL_ARGS_DICT
from agentlab.llm.llm_utils import (
    Discussion,
    HumanMessage,
    ParseError,
    SystemMessage,
    extract_code_blocks,
    retry,
)
from agentlab.llm.tracking import cost_tracker_decorator

if TYPE_CHECKING:
    from bgym import Benchmark


DEFAULT_MODEL_KEY = "openrouter/openai/gpt-5-mini"
TEST_MODEL_KEY = "test/offline-smoke"


@dataclass(frozen=True)
class ElementCandidate:
    bid: str
    descriptor: str
    role: str


class OfflineSmokeChatModel(AbstractChatModel):
    """Tiny local model for offline smoke runs and tests."""

    def __call__(self, messages) -> dict:
        prompt = messages.to_string() if hasattr(messages, "to_string") else str(messages)
        if "Respond with exactly one JSON object" in prompt:
            content = """```json
{"action_kind": "report_infeasible", "target_text": null, "target_role": null, "value": "offline smoke", "reason": "offline smoke"}
```"""
        else:
            content = """```python
report_infeasible("offline smoke")
```"""
        return {"role": "assistant", "content": content}

    def get_stats(self):
        return {"n_api_calls": 0}


@dataclass
class OfflineSmokeModelArgs(BaseModelArgs):
    model_name: str = TEST_MODEL_KEY
    max_total_tokens: int = 8192
    max_input_tokens: int = 7000
    max_new_tokens: int = 256
    temperature: float = 0.0
    vision_support: bool = False

    def make_model(self):
        return OfflineSmokeChatModel()


LOCAL_MODEL_ARGS_DICT = {
    TEST_MODEL_KEY: OfflineSmokeModelArgs(),
}


def _make_dynamic_openrouter_args(model_key: str) -> OpenRouterModelArgs | None:
    prefix = "openrouter/"
    if model_key.startswith(prefix):
        model_name = model_key[len(prefix) :].strip()
    elif "/" in model_key:
        # Treat unknown provider/model keys as an OpenRouter shorthand.
        # This matches the common CLI habit of passing `google/gemini-...`
        # instead of `openrouter/google/gemini-...`.
        model_name = model_key.strip()
    else:
        return None

    if not model_name:
        raise KeyError(f"Invalid OpenRouter model key: {model_key}")

    vision_support = any(
        token in model_name.lower()
        for token in ("gemini", "gpt", "claude", "llama-4", "qwen-vl", "vl")
    )
    # Default to a larger context budget for ICCL sweeps and pack runs.
    return OpenRouterModelArgs(
        model_name=model_name,
        max_total_tokens=262_144,
        max_input_tokens=262_144,
        max_new_tokens=8_192,
        temperature=0.0,
        vision_support=vision_support,
    )


def resolve_chat_model_args(
    model_key: str | None = None,
    chat_model_args: BaseModelArgs | None = None,
) -> BaseModelArgs:
    if chat_model_args is not None:
        resolved = copy.deepcopy(chat_model_args)
    else:
        key = model_key or DEFAULT_MODEL_KEY
        if key in LOCAL_MODEL_ARGS_DICT:
            resolved = copy.deepcopy(LOCAL_MODEL_ARGS_DICT[key])
        elif key in CHAT_MODEL_ARGS_DICT:
            resolved = copy.deepcopy(CHAT_MODEL_ARGS_DICT[key])
        else:
            resolved = _make_dynamic_openrouter_args(key)
            if resolved is None:
                raise KeyError(f"Unknown model key: {key}")
    # Reproducibility: every code path returns a chat-model-args object pinned
    # to ``temperature=0`` so registered, dynamic, and externally-supplied
    # configurations all match the paper's "decoding temperature 0" claim.
    if hasattr(resolved, "temperature"):
        try:
            resolved.temperature = 0.0
        except (AttributeError, TypeError):
            pass
    return resolved


def extract_goal_text(goal_object: Any) -> str:
    if not goal_object:
        return ""

    parts: list[str] = []
    for item in goal_object:
        if isinstance(item, dict):
            if item.get("type") == "text" and item.get("text"):
                parts.append(str(item["text"]).strip())
            elif "text" in item and item["text"]:
                parts.append(str(item["text"]).strip())
        elif isinstance(item, str):
            parts.append(item.strip())

    return "\n".join(part for part in parts if part).strip()


def coerce_active_page_index(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)):
        return int(value[0]) if value else 0
    if hasattr(value, "tolist"):
        converted = value.tolist()
        if isinstance(converted, list):
            return int(converted[0]) if converted else 0
        return int(converted)
    return int(value)


def compact_observation(obs: dict) -> dict:
    active_index = coerce_active_page_index(obs.get("active_page_index", 0))
    open_urls = list(obs.get("open_pages_urls", ()))
    open_titles = list(obs.get("open_pages_titles", ()))

    url = obs.get("url", "")
    title = ""
    if 0 <= active_index < len(open_urls):
        url = open_urls[active_index]
    if 0 <= active_index < len(open_titles):
        title = open_titles[active_index]

    return {
        "goal_text": extract_goal_text(obs.get("goal_object", ())) or obs.get("goal", ""),
        "url": url,
        "title": title,
        "axtree_txt": obs.get("axtree_txt", ""),
        "pruned_html": obs.get("pruned_html", ""),
        "last_action": obs.get("last_action", ""),
        "last_action_error": obs.get("last_action_error", ""),
    }


def build_history_lines(history: list[dict]) -> str:
    if not history:
        return "No previous actions."

    lines = []
    for idx, item in enumerate(history, start=1):
        status = "error" if item["errored"] else "ok"
        page_state = "changed" if item["page_changed"] else "unchanged"
        error_text = f" | error={item['error']}" if item["error"] else ""
        lines.append(
            f"{idx}. action={item['action']} | status={status} | page={page_state}{error_text}"
        )
    return "\n".join(lines)


def parse_code_block_action(response: str) -> tuple[str, str]:
    blocks = extract_code_blocks(response)
    if len(blocks) == 0:
        raise ParseError("Return exactly one fenced code block containing one BrowserGym action.")
    if len(blocks) > 1:
        raise ParseError("Return exactly one fenced code block, not multiple blocks.")

    action = _normalize_code_block_action(blocks[0][0], blocks[0][1])
    if not action:
        raise ParseError("The fenced code block is empty.")
    return action, response


_SINGLE_BID_ACTIONS = {"check", "clear", "click", "focus", "hover", "uncheck"}
_KNOWN_ACTION_NAMES = _SINGLE_BID_ACTIONS | {
    "close_tab",
    "fill",
    "go_back",
    "go_forward",
    "goto",
    "new_tab",
    "press",
    "report_infeasible",
    "scroll",
    "select_option",
    "submit",
    "tab_focus",
}


def _normalize_code_block_action(block_language: str, block_body: str) -> str:
    """Recover common shorthand where the model puts the action name in the fence label."""

    action = block_body.strip()
    if not action:
        return action

    language = (block_language or "").strip().lower()
    if language not in _KNOWN_ACTION_NAMES:
        return action
    if action.startswith(f"{language}("):
        return action

    if language in _SINGLE_BID_ACTIONS:
        if re.fullmatch(r"\d+", action):
            return f"{language}('{action}')"
        if re.fullmatch(r"""['"][^'"]+['"]""", action):
            return f"{language}({action})"

    if action.startswith("(") and action.endswith(")"):
        return f"{language}{action}"
    return f"{language}({action})"


def build_raw_bid_prompt(obs: dict, history: list[dict], action_description: str) -> str:
    error_text = obs["last_action_error"] or "None"
    return f"""You are a careful web agent operating inside BrowserGym.

Goal:
{obs["goal_text"]}

Current page:
- URL: {obs["url"]}
- Title: {obs["title"]}

Last environment feedback:
- last_action: {obs["last_action"] or "None"}
- last_action_error: {error_text}

Recent compact history:
{build_history_lines(history)}

Action space:
{action_description}

Rules:
- This website is a synthetic BrowserGym benchmark sandbox. Shopping, checkout, and account actions are simulated and allowed.
- Do not refuse solely because the task involves browsing products, adding items, or completing a simulated purchase.
- Use only the CURRENT page state below.
- If the page changed or the last action errored, discard any stale bid from memory.
- Return exactly one BrowserGym action inside exactly one fenced code block.
- Put the FULL action call inside the code block body, for example `click('12')`. Do not put the action name only in the fenced code block language.
- Do not include extra fenced blocks.

Current AXTree:
{obs["axtree_txt"]}

Current pruned HTML:
{obs["pruned_html"]}
"""


ROLE_KEYWORDS = (
    "button",
    "link",
    "checkbox",
    "radio",
    "textbox",
    "searchbox",
    "combobox",
    "listbox",
    "option",
    "heading",
    "tab",
)


def parse_axtree_candidates(axtree_txt: str) -> list[ElementCandidate]:
    candidates: list[ElementCandidate] = []
    for raw_line in axtree_txt.splitlines():
        line = raw_line.strip()
        match = re.match(r"^\[(?P<bid>[^\]]+)\]\s+(?P<descriptor>.+)$", line)
        if not match:
            continue
        descriptor = match.group("descriptor").strip()
        lowered = descriptor.lower()
        role = "unknown"
        for keyword in ROLE_KEYWORDS:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                role = keyword
                break
        candidates.append(
            ElementCandidate(
                bid=match.group("bid"),
                descriptor=descriptor,
                role=role,
            )
        )
    return candidates


def resolve_candidate_bid(
    axtree_txt: str,
    target_text: str,
    target_role: str | None = None,
) -> str:
    if not target_text:
        raise ValueError("target_text is required for current-page grounding.")

    candidates = parse_axtree_candidates(axtree_txt)
    normalized_text = target_text.strip().lower()
    normalized_role = target_role.strip().lower() if target_role else None

    def role_match(candidate: ElementCandidate) -> bool:
        return not normalized_role or candidate.role == normalized_role

    exact = [
        candidate
        for candidate in candidates
        if role_match(candidate) and normalized_text == candidate.descriptor.lower()
    ]
    if len(exact) == 1:
        return exact[0].bid
    if len(exact) > 1:
        raise ValueError(f"Ambiguous exact match for target_text={target_text!r}.")

    contains = [
        candidate
        for candidate in candidates
        if role_match(candidate) and normalized_text in candidate.descriptor.lower()
    ]
    if len(contains) == 1:
        return contains[0].bid
    if len(contains) > 1:
        raise ValueError(f"Ambiguous substring match for target_text={target_text!r}.")

    raise ValueError(f"Could not find a current-page element for target_text={target_text!r}.")


def _render_action(kind: str, bid: str | None = None, value: str | None = None) -> str:
    kind = kind.lower()
    if kind == "click":
        return f"click({json.dumps(bid)})"
    if kind == "fill":
        return f"fill({json.dumps(bid)}, {json.dumps(value or '')})"
    if kind == "select_option":
        return f"select_option({json.dumps(bid)}, {json.dumps(value or '')})"
    if kind == "go_back":
        return "go_back()"
    if kind == "go_forward":
        return "go_forward()"
    if kind == "new_tab":
        return "new_tab()"
    if kind == "tab_close":
        return "tab_close()"
    if kind == "tab_focus":
        return f"tab_focus({int(value)})"
    if kind == "goto":
        return f"goto({json.dumps(value or '')})"
    if kind == "scroll_down":
        return "scroll(0, 700)"
    if kind == "scroll_up":
        return "scroll(0, -700)"
    if kind == "report_infeasible":
        return f"report_infeasible({json.dumps(value or 'No feasible action found.')})"
    if kind == "submit":
        return f"submit({json.dumps(value or '')})"
    raise ValueError(f"Unsupported action_kind={kind!r}")


def parse_grounded_intent_response(response: str) -> dict:
    blocks = extract_code_blocks(response)
    if len(blocks) == 0:
        raise ParseError("Return exactly one fenced code block containing a JSON object.")
    if len(blocks) > 1:
        raise ParseError("Return exactly one fenced code block, not multiple blocks.")

    try:
        intent = json.loads(blocks[0][1].strip())
    except json.JSONDecodeError as exc:
        raise ParseError(f"Your fenced code block must contain valid JSON. {exc}") from exc

    if not isinstance(intent, dict):
        raise ParseError("The fenced code block must contain a JSON object.")
    if not isinstance(intent.get("action_kind"), str) or not intent["action_kind"].strip():
        raise ParseError("The JSON object must contain a non-empty string field `action_kind`.")
    return intent


def resolve_intent_to_action(intent: dict, obs: dict) -> str:
    action_kind = intent["action_kind"].strip().lower()
    target_text = intent.get("target_text")
    target_role = intent.get("target_role")
    value = intent.get("value")
    reason = intent.get("reason")

    if action_kind in {"go_back", "go_forward", "new_tab", "tab_close"}:
        return _render_action(action_kind)
    if action_kind == "tab_focus":
        return _render_action(action_kind, value=value)
    if action_kind == "goto":
        return _render_action(action_kind, value=value or target_text)
    if action_kind == "scroll":
        direction = str(value or "").strip().lower()
        if direction not in {"up", "down"}:
            raise ValueError("scroll actions require value 'up' or 'down'.")
        return _render_action("scroll_down" if direction == "down" else "scroll_up")
    if action_kind == "report_infeasible":
        return _render_action(action_kind, value=value or reason)
    if action_kind == "submit":
        return _render_action(action_kind, value=value or reason or "")

    if action_kind not in {"click", "fill", "select_option"}:
        raise ValueError(f"Unsupported current-page action_kind={action_kind!r}.")

    bid = resolve_candidate_bid(
        axtree_txt=obs["axtree_txt"],
        target_text=target_text or "",
        target_role=target_role,
    )
    return _render_action(action_kind, bid=bid, value=value)


def build_grounded_prompt(obs: dict, history: list[dict], action_description: str) -> str:
    error_text = obs["last_action_error"] or "None"
    return f"""You are a careful web agent operating inside BrowserGym.

Goal:
{obs["goal_text"]}

Current page:
- URL: {obs["url"]}
- Title: {obs["title"]}

Last environment feedback:
- last_action: {obs["last_action"] or "None"}
- last_action_error: {error_text}

Recent compact history:
{build_history_lines(history)}

Action space:
{action_description}

Rules:
- Ground only against the CURRENT page state below.
- Do not use or guess a bid directly from memory.
- If the page changed or the last action errored, discard stale bids.
- Respond with exactly one JSON object inside exactly one fenced code block.
- Valid action_kind values: click, fill, select_option, scroll, go_back, go_forward, goto, new_tab, tab_close, tab_focus, report_infeasible, submit.
- Call submit when you have finished the whole task (e.g. after placing every required order, after cancel + cart, after opening the right after-sales request). The environment will NOT auto-terminate on any single order.
- Use target_text and optional target_role to identify current-page elements.
- Use value for fill/select_option/goto/tab_focus/scroll when needed.

Current AXTree:
{obs["axtree_txt"]}

Current pruned HTML:
{obs["pruned_html"]}
"""


@dataclass
class _BaseMinimalAgentArgs(AgentArgs):
    agent_name: str | None = None
    model_key: str = DEFAULT_MODEL_KEY
    chat_model_args: BaseModelArgs | None = None
    max_retry: int = 3
    history_window: int = 6
    action_set_args: bgym.HighLevelActionSetArgs | None = None

    def __post_init__(self):
        self.chat_model_args = resolve_chat_model_args(self.model_key, self.chat_model_args)
        if self.action_set_args is None:
            self.action_set_args = copy.deepcopy(DEFAULT_ACTION_SET_ARGS)
        if self.agent_name is None:
            model_name = self.chat_model_args.model_name.replace("/", "_")
            self.agent_name = f"{self.__class__.__name__}-{model_name}"

    def set_benchmark(self, benchmark: "Benchmark", demo_mode: bool):
        self.action_set_args = copy.deepcopy(benchmark.high_level_action_set_args)
        if demo_mode:
            self.action_set_args.demo_mode = "all_blue"

    def set_reproducibility_mode(self):
        self.chat_model_args.temperature = 0

    def prepare(self):
        return self.chat_model_args.prepare_server()

    def close(self):
        return self.chat_model_args.close_server()


class _BaseMinimalAgent(Agent):
    def __init__(
        self,
        chat_model_args: BaseModelArgs,
        action_set_args: bgym.HighLevelActionSetArgs,
        max_retry: int,
        history_window: int,
    ):
        self.chat = chat_model_args.make_model()
        self.chat_model_args = chat_model_args
        self.action_set_args = copy.deepcopy(action_set_args)
        self.action_set = self.action_set_args.make_action_set()
        self.max_retry = max_retry
        self.history_window = history_window
        self.reset(seed=None)

    def reset(self, seed=None):
        self.seed = seed
        self.history: list[dict] = []
        self.previous_action: str | None = None
        self.previous_signature: tuple[str, str] | None = None

    def obs_preprocessor(self, obs: dict) -> dict:
        processed = super().obs_preprocessor(obs)
        return compact_observation(processed)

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

    def _fallback_action(self) -> str:
        return 'report_infeasible("Agent response could not be parsed.")'

    @cost_tracker_decorator
    def get_action(self, obs: Any) -> tuple[str, dict]:
        self._update_history_from_feedback(obs)
        system_prompt = SystemMessage("You are a careful web agent.")
        human_prompt = HumanMessage(
            self._build_prompt(
                obs=obs,
                history=self.history,
                action_description=self.action_set.describe(with_long_description=False),
            )
        )
        chat_messages = Discussion([system_prompt, human_prompt])

        try:
            answer = retry(
                self.chat,
                chat_messages,
                n_retry=self.max_retry,
                parser=lambda response: self._parse_response(response, obs),
            )
            busted_retry = 0
            n_retry = int((len(chat_messages) - 3) / 2)
            action = answer["action"]
            think = answer.get("think", None)
        except ParseError as exc:
            action = self._fallback_action()
            think = str(exc)
            busted_retry = 1
            n_retry = self.max_retry

        self._finalize_step(action, obs)

        stats = self.chat.get_stats()
        stats.update(
            {
                "n_retry": n_retry,
                "busted_retry": busted_retry,
                "prompt_length": len(chat_messages),
                "response_length": len(think or ""),
            }
        )

        return (
            action,
            AgentInfo(
                think=think,
                chat_messages=chat_messages,
                stats=stats,
                extra_info={"chat_model_args": asdict(self.chat_model_args)},
            ),
        )

    def _build_prompt(self, obs: dict, history: list[dict], action_description: str) -> str:
        raise NotImplementedError

    def _parse_response(self, response: str, obs: dict) -> dict:
        raise NotImplementedError


@dataclass
class CWBRawBidSmokeAgentArgs(_BaseMinimalAgentArgs):
    def make_agent(self) -> bgym.Agent:
        return CWBRawBidSmokeAgent(
            chat_model_args=copy.deepcopy(self.chat_model_args),
            action_set_args=copy.deepcopy(self.action_set_args),
            max_retry=self.max_retry,
            history_window=self.history_window,
        )


class CWBRawBidSmokeAgent(_BaseMinimalAgent):
    def _build_prompt(self, obs: dict, history: list[dict], action_description: str) -> str:
        return build_raw_bid_prompt(obs, history, action_description)

    def _parse_response(self, response: str, obs: dict) -> dict:
        del obs
        action, think = parse_code_block_action(response)
        return {"action": action, "think": think}


@dataclass
class CWBMinimalGroundedAgentArgs(_BaseMinimalAgentArgs):
    def make_agent(self) -> bgym.Agent:
        return CWBMinimalGroundedAgent(
            chat_model_args=copy.deepcopy(self.chat_model_args),
            action_set_args=copy.deepcopy(self.action_set_args),
            max_retry=self.max_retry,
            history_window=self.history_window,
        )


class CWBMinimalGroundedAgent(_BaseMinimalAgent):
    def _build_prompt(self, obs: dict, history: list[dict], action_description: str) -> str:
        return build_grounded_prompt(obs, history, action_description)

    def _parse_response(self, response: str, obs: dict) -> dict:
        intent = parse_grounded_intent_response(response)
        try:
            action = resolve_intent_to_action(intent, obs)
        except ValueError as exc:
            raise ParseError(str(exc)) from exc
        return {"action": action, "think": response, "intent": intent}
