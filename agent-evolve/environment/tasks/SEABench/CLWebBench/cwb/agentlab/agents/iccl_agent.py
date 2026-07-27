"""ICCL agent that carries over raw per-task transcripts across tasks."""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

_ICCL_LOGGER = logging.getLogger(__name__)

import bgym
import openai
from browsergym.experiments.agent import Agent, AgentInfo
from browsergym.experiments.utils import count_tokens
from browsergym.utils.obs import flatten_axtree_to_str

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.agents.minimal_agent import (
    DEFAULT_ACTION_SET_ARGS,
    DEFAULT_MODEL_KEY,
    compact_observation,
    resolve_chat_model_args,
)

ensure_agentlab_available()

from agentlab.agents.agent_args import AgentArgs
from agentlab.llm.base_api import BaseModelArgs
from agentlab.llm.llm_utils import (
    Discussion,
    HumanMessage,
    ParseError,
    SystemMessage,
    parse_html_tags_raise,
    retry,
)
from agentlab.llm import tracking as llm_tracking
from agentlab.llm.tracking import cost_tracker_decorator

from cwb.agentlab.agents.memory import (
    DifficultyGatedRAGMemory,
    InjectedOverlapMemory,
    MemoryRendering,
    MemoryStrategy,
    RAGMemory,
    RawHistoryMemory,
    RollingSummaryMemory,
)


TOKEN_COUNT_MODEL = "gpt-4"
DEFAULT_HISTORY_K = 10
DEFAULT_HISTORY_AXTREE_MAX_LINES = 80
DEFAULT_CURRENT_TASK_TRACE_WINDOW = 6
DEFAULT_PROMPT_TOKEN_MARGIN = 256


@dataclass
class TaskTranscriptStep:
    step: int
    url: str
    title: str
    history_axtree_txt: str
    reasoning: str
    action: str
    last_action: str = ""
    last_action_error: str = ""


@dataclass
class TaskTranscriptRecord:
    instruction: str
    steps: list[TaskTranscriptStep] = field(default_factory=list)


@dataclass
class HistorySelection:
    history_text: str
    retained_records: list[TaskTranscriptRecord]
    requested_tasks: int
    dropped_tasks: int
    truncated_steps: int
    prompt_input_tokens: int
    prompt_input_limit: int | None


def history_policy_label(history_policy: str, history_k: int | None) -> str:
    if history_policy == "iso":
        return "ISO"
    if history_policy == "full":
        return "Full"
    return f"K={history_k}"


def _limit_lines(text: str, max_lines: int) -> str:
    if max_lines <= 0:
        return ""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text.strip()
    return "\n".join(lines[:max_lines]).strip()


def normalize_history_axtree_for_prompt(
    raw_obs: dict | None,
    fallback_axtree_txt: str,
    max_lines: int,
) -> str:
    axtree_txt = fallback_axtree_txt or ""
    if raw_obs and raw_obs.get("axtree_object"):
        try:
            axtree_txt = flatten_axtree_to_str(
                raw_obs["axtree_object"],
                extra_properties=raw_obs.get("extra_element_properties"),
                filter_visible_only=True,
                remove_redundant_static_text=True,
            )
        except Exception:
            axtree_txt = fallback_axtree_txt or ""
    return _limit_lines(axtree_txt, max_lines=max_lines)


def compact_contextual_observation(
    raw_obs: dict,
    processed_obs: dict | None,
    history_axtree_max_lines: int,
) -> dict:
    processed = compact_observation(processed_obs or raw_obs)
    processed["history_axtree_txt"] = normalize_history_axtree_for_prompt(
        raw_obs=raw_obs,
        fallback_axtree_txt=processed.get("axtree_txt", ""),
        max_lines=history_axtree_max_lines,
    )
    return processed


# Historical note: an earlier version forced Qwen to text-react because we
# observed that named/required tool_choice could eliminate available
# OpenRouter endpoints. Re-tested on 2026-05-04: `tool_choice=auto`,
# `required`, and named-function ALL route fine for Qwen3-30B via OpenRouter.
# Switching Qwen to tool_calling because text-react causes ~97% parse-fail
# rate (Qwen often emits natural-language descriptions rather than the
# requested `<action>name(args)</action>` syntax).
_TEXT_REACT_MODEL_PREFIXES = frozenset()
# Tool-calling: DeepSeek (deepseek/<sku> OpenRouter and deepseek-v4-<flavor>
# native), Qwen on OpenRouter, Llama, and Phi. `_tool_choice_request`
# applies model-specific tool_choice tuning where needed.
_TOOL_CALLING_MODEL_PREFIXES = frozenset(
    {
        "deepseek/",      # OpenRouter-routed DeepSeek (named-function tool_choice)
        "deepseek-v4-",   # native api.deepseek.com (auto-only)
        "meta-llama/",
        "microsoft/",
        "qwen/",          # OpenRouter Qwen (verified named/required/auto all work)
        "z-ai/",          # GLM: named-function avoids "click 42" (no quotes) failure mode
        "google/",        # Gemini via OpenRouter (OpenAI-compatible)
        "openai/",        # GPT family (canonical OpenAI tool calling)
    }
)


def _model_uses_text_react(model_name: str) -> bool:
    return any(model_name.lower().startswith(p) for p in _TEXT_REACT_MODEL_PREFIXES)


def _model_uses_tool_calling(model_name: str) -> bool:
    if _model_uses_text_react(model_name):
        return False
    return any(model_name.lower().startswith(p) for p in _TOOL_CALLING_MODEL_PREFIXES)


def _is_deepseek_native(model_name: str) -> bool:
    """True for native api.deepseek.com model names like `deepseek-v4-flash`.

    Distinct from `deepseek/<sku>` which routes through OpenRouter.
    """
    name = model_name.lower()
    return name.startswith("deepseek-") and not name.startswith("deepseek/")


def _action_protocol_label(use_tool_calling: bool) -> str:
    return "tool_calling" if use_tool_calling else "text_react"


_BROWSER_ACTION_TOOL = {
    "type": "function",
    "function": {
        "name": "browser_action",
        "description": "Perform exactly one browser action to progress toward the task goal.",
        "parameters": {
            "type": "object",
            "properties": {
                "think": {
                    "type": "string",
                    "description": "Step-by-step reasoning about what to do next.",
                },
                "action": {
                    "type": "string",
                    "description": "Exactly one BrowserGym action call, e.g. click('42').",
                },
            },
            "required": ["action"],
        },
    },
}


_ACTION_CALL_RE = re.compile(
    r"\b(?:noop|scroll|fill|select_option|click|dblclick|hover|press|focus|clear|"
    r"drag_and_drop|upload_file|go_back|go_forward|goto|tab_close|tab_focus|"
    r"new_tab|report_infeasible|submit)\s*\([^()\r\n]*\)"
)


def _first_valid_action_candidate(text: str, action_set: bgym.HighLevelActionSet) -> str | None:
    for match in _ACTION_CALL_RE.finditer(text):
        action = match.group(0).strip()
        try:
            action_set.to_python_code(action)
        except Exception:
            continue
        return action
    return None


def _token_usage_from_response(resp, chat_model) -> dict:
    usage_obj = getattr(resp, "usage", None)
    if not usage_obj:
        return {}
    input_tokens = (
        getattr(usage_obj, "input_tokens", None)
        or getattr(usage_obj, "prompt_tokens", None)
        or 0
    )
    output_tokens = (
        getattr(usage_obj, "output_tokens", None)
        or getattr(usage_obj, "completion_tokens", None)
        or 0
    )
    cost = getattr(usage_obj, "cost", None)
    if cost is None:
        cost = (
            input_tokens * float(getattr(chat_model, "input_cost", 0.0) or 0.0)
            + output_tokens * float(getattr(chat_model, "output_cost", 0.0) or 0.0)
        )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost": cost,
        "n_api_calls": 1,
    }


def _add_usage_to_active_tracker(usage: dict) -> None:
    tracker = getattr(llm_tracking.TRACKER, "instance", None)
    if isinstance(tracker, llm_tracking.LLMTracker):
        tracker(
            int(usage.get("input_tokens") or 0),
            int(usage.get("output_tokens") or 0),
            float(usage.get("cost") or 0.0),
        )


def _extract_retry_wait_time(error_message: str, min_retry_wait_time: float) -> float:
    match = re.search(r"try again in (\d+(\.\d+)?)s", error_message)
    if match:
        return max(min_retry_wait_time, float(match.group(1)))
    return min_retry_wait_time


def _is_unrecoverable_api_error(exc: openai.OpenAIError) -> bool:
    """Return True for hard errors that retrying with the same key cannot fix.

    402 Insufficient credits, 401 Unauthorized, 403 ToS / model-blocked: no
    amount of waiting will resolve these — the caller needs to swap the key
    or the model.

    Also a small set of 400 invalid_request_error variants that signal a
    request-format bug rather than a transient state (e.g. DeepSeek native's
    "reasoning_content must be passed back" — retrying the same malformed
    request is guaranteed to fail with the same error). Failing fast here
    prevents stacked retry loops (this function + agentlab's outer retry())
    from burning ~30+ minutes per task of pointless 60s sleeps before the
    sweep finally errors out.
    """
    status = getattr(exc, "status_code", None)
    if status in (401, 402, 403):
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "insufficient credits",
            "insufficient_quota",
            "quota_exceeded",
            "invalid_api_key",
            # DeepSeek thinking-mode contract violations — fix the request,
            # don't retry. Caught by the message replay path in
            # `_call_with_tool_use` which now preserves reasoning_content.
            "reasoning_content in the thinking mode",
            "must be passed back to the api",
        )
    )


def _tool_api_call_with_retries(chat_model, request_kwargs: dict[str, Any]):
    max_server_retry = max(1, int(getattr(chat_model, "max_retry", 1) or 1))
    min_retry_wait_time = float(getattr(chat_model, "min_retry_wait_time", 60) or 60)
    last_error: openai.OpenAIError | None = None

    for attempt in range(max_server_retry):
        try:
            return chat_model.client.chat.completions.create(**request_kwargs)
        except openai.OpenAIError as exc:
            last_error = exc
            if _is_unrecoverable_api_error(exc):
                _ICCL_LOGGER.error(
                    "Tool-call API request failed for %s with unrecoverable error: %s. Aborting retries.",
                    getattr(chat_model, "model_name", "<unknown-model>"),
                    exc,
                )
                raise
            if attempt + 1 >= max_server_retry:
                raise
            error_message = str(exc)
            wait_time = _extract_retry_wait_time(error_message, min_retry_wait_time)
            _ICCL_LOGGER.warning(
                "Tool-call API request failed for %s: %s. Retrying %d/%d after %.1fs.",
                getattr(chat_model, "model_name", "<unknown-model>"),
                error_message,
                attempt + 1,
                max_server_retry,
                wait_time,
            )
            time.sleep(wait_time)

    if last_error is not None:
        raise last_error
    raise RuntimeError("Tool-call API retry loop exited without a response or captured error.")


def _extract_message_reasoning(msg) -> str:
    """Pull free-form reasoning text out of an assistant message.

    DeepSeek (and some OpenRouter routes) place the chain-of-thought either
    in ``message.content`` or in a separate ``reasoning_content`` field
    (DeepSeek thinking-mode SKUs) rather than inside the tool call's
    ``arguments``. Treat both as valid sources so we don't lose reasoning.
    Strip any residual ``<think>...</think>`` wrapper.
    """
    candidates = []
    reasoning_content = getattr(msg, "reasoning_content", None)
    if isinstance(reasoning_content, str):
        candidates.append(reasoning_content)
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        candidates.append(content)
    for raw in candidates:
        text = raw or ""
        if "<think>" in text and "</think>" in text:
            inner = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
            if inner:
                text = "\n".join(part.strip() for part in inner if part.strip())
        text = text.strip()
        if text:
            return text
    return ""


def _tool_choice_request(model_name: str) -> str | dict[str, Any]:
    """Return the tool_choice payload best aligned with provider docs.

    Three regimes:
      * DeepSeek native (api.deepseek.com): only `"auto"` is accepted —
        `"required"` and the named-function form both raise
        `deepseek-reasoner does not support this tool_choice`. Empirically
        verified against deepseek-v4-flash on 2026-05-02.
      * DeepSeek on OpenRouter: documented function-specific object form
        works on the OpenRouter routes that survive provider filtering.
      * Other tool-calling families (meta-llama, microsoft): "required"
        is the most portable form and keeps the model from emitting plain
        text instead of a tool call.
    """
    name = model_name.lower()
    if _is_deepseek_native(name):
        return "auto"
    # Named-function tool_choice for these — empirically the most reliable form
    # for forcing a structured action call:
    #   * deepseek/   — already documented; required+auto sometimes return text
    #   * z-ai/ (GLM) — auto/required give bare "click 42" (no quotes); named gives "click('42')"
    #   * google/, openai/ — OpenAI-compatible spec; named avoids any free-text leak
    if (
        name.startswith("deepseek/")
        or name.startswith("z-ai/")
        or name.startswith("google/")
        or name.startswith("openai/")
    ):
        return {
            "type": "function",
            "function": {"name": "browser_action"},
        }
    # Fallback for meta-llama/microsoft/qwen — "required" is the most portable
    return "required"


def _provider_preferences_for_tool_use(model_name: str) -> dict[str, Any] | None:
    """Constrain OpenRouter routing for DeepSeek tool-calling requests.

    DeepSeek's official docs state `deepseek-reasoner` does not support
    function calling. OpenRouter's routing docs expose `require_parameters`
    and provider filtering in the request `provider` object.

    Empirically, the unstable failures are coming specifically from the
    `deepseek` provider route returning `deepseek-reasoner`. Keeping tool
    calling while excluding that provider and requiring parameter
    compatibility preserves successful OpenRouter-hosted routes without
    falling back to text ReAct.

    Skipped entirely for DeepSeek-native (api.deepseek.com) since provider
    routing is OpenRouter-specific and api.deepseek.com would 400 on it.
    """
    if _is_deepseek_native(model_name):
        return None
    if model_name.lower().startswith("deepseek/"):
        return {
            "require_parameters": True,
            "ignore": ["deepseek"],
        }
    return None


def _thinking_payload(model_name: str) -> dict[str, Any] | None:
    """Disable thinking mode for DeepSeek native.

    Per https://api-docs.deepseek.com/zh-cn/guides/thinking_mode, deepseek-v4-*
    defaults to thinking mode (`默认思考开关为 enabled`), which bills the chain-of-
    thought as `reasoning_content` output tokens (~20-30% completion overhead in
    our smoke). For agent runs we don't consume `reasoning_content`, so it's
    pure waste; non-thinking is also faster wall-clock.

    For OpenRouter-routed DeepSeek the toggle is provider-side and not
    addressable here — skip.
    """
    if _is_deepseek_native(model_name):
        return {"thinking": {"type": "disabled"}}
    return None


# Models routed via OpenRouter where reasoning is ON by default but the
# response puts the chain-of-thought in `message.reasoning` and only the
# final answer (or nothing, if budget is consumed) in `message.content`.
# Our text-ReAct parser reads `content`, so reasoning bleeds the budget
# without producing parseable output. Disable via `reasoning.enabled=false`.
_OPENROUTER_DISABLE_REASONING_PREFIXES = (
    "z-ai/",        # GLM family — defaults to reasoning ON
    "deepseek/",    # OpenRouter-routed DeepSeek — for w/o-thinking runs
)


def _openrouter_reasoning_payload(model_name: str) -> dict[str, Any] | None:
    """Disable OpenRouter-side reasoning for models that default it ON.
    Returns ``{"reasoning": {"enabled": false}}`` payload or None."""
    if _is_deepseek_native(model_name):
        return None  # native DeepSeek uses its own thinking knob
    for pref in _OPENROUTER_DISABLE_REASONING_PREFIXES:
        if model_name.startswith(pref):
            return {"reasoning": {"enabled": False}}
    return None


def _build_extra_body(model_name: str) -> dict[str, Any] | None:
    """Combine provider and thinking knobs into a single extra_body payload."""
    body: dict[str, Any] = {}
    pp = _provider_preferences_for_tool_use(model_name)
    if pp is not None:
        body["provider"] = pp
    th = _thinking_payload(model_name)
    if th is not None:
        body.update(th)
    rp = _openrouter_reasoning_payload(model_name)
    if rp is not None:
        body.update(rp)
    return body or None


def _call_with_tool_use(
    *,
    chat_model,
    model_name: str,
    messages: Discussion,
    action_set: bgym.HighLevelActionSet,
    max_retry: int,
) -> tuple[dict, dict]:
    """Call the model via tool-calling API. Returns (answer_dict, usage_dict).

    For DeepSeek-on-OpenRouter, align with the documented function-specific
    `tool_choice` object and request provider-side parameter compatibility.
    For the other families already working here, keep the existing
    `tool_choice="required"` behavior.
    """
    client = chat_model.client
    oai_messages: list[dict] = list(messages.to_openai())
    tool_choice = _tool_choice_request(model_name)
    extra_body = _build_extra_body(model_name)

    last_exc: ParseError | None = None
    usage: dict = {}
    prev_msg = None

    for attempt in range(max_retry + 1):
        try:
            request_kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": oai_messages,
                "tools": [_BROWSER_ACTION_TOOL],
                "tool_choice": tool_choice,
                "temperature": chat_model.temperature,
                "max_tokens": chat_model.max_tokens,
            }
            if extra_body is not None:
                request_kwargs["extra_body"] = extra_body

            resp = _tool_api_call_with_retries(chat_model, request_kwargs)
            resp_usage = _token_usage_from_response(resp, chat_model)
            if resp_usage:
                _add_usage_to_active_tracker(resp_usage)
                for key in ("input_tokens", "output_tokens", "total_tokens", "cost", "n_api_calls"):
                    usage[key] = usage.get(key, 0) + resp_usage.get(key, 0)
            msg = resp.choices[0].message
            prev_msg = msg

            if not msg.tool_calls:
                raise ParseError("Model returned no tool call.")
            if len(msg.tool_calls) != 1:
                raise ParseError(f"Model returned {len(msg.tool_calls)} tool calls; expected exactly one.")

            raw_args = msg.tool_calls[0].function.arguments
            # Strip any residual <think>...</think> blocks that leaked into arguments.
            if "<think>" in raw_args:
                raw_args = re.sub(r"<think>.*?</think>\s*", "", raw_args, flags=re.DOTALL).strip()

            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise ParseError(
                    f"Tool call arguments were not valid JSON ({exc}). "
                    "Please call browser_action with a properly structured JSON object."
                ) from exc

            action = (args.get("action") or "").strip()
            think = (args.get("think") or "").strip()
            if not think:
                # DeepSeek and similar models often emit reasoning in `content` /
                # `reasoning_content` instead of inside the tool-call arguments.
                think = _extract_message_reasoning(msg)
            if not action:
                raise ParseError("Tool call has empty 'action'.")

            try:
                action_set.to_python_code(action)
            except Exception as exc:
                raise ParseError(
                    f"Error while parsing action: {exc}\n"
                    "Make sure the action is exactly one valid BrowserGym action."
                ) from exc

            return {"reasoning": think, "action": action}, usage

        except ParseError as exc:
            last_exc = exc
            # Build a proper OpenAI tool-calling retry: the assistant message must carry
            # its tool_calls, and the follow-up must use role="tool" with tool_call_id.
            if prev_msg and prev_msg.tool_calls:
                tc = prev_msg.tool_calls[0]
                replay_msg = {
                    "role": "assistant",
                    "content": prev_msg.content,
                    "tool_calls": [{
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }],
                }
                # DeepSeek native (api.deepseek.com) thinking-mode REQUIRES the
                # assistant's `reasoning_content` to be passed back when we
                # continue the conversation, otherwise it 400s with
                # "The `reasoning_content` in the thinking mode must be passed
                # back to the API.". Other providers ignore the field, so this
                # is harmless cross-model.
                reasoning_content = getattr(prev_msg, "reasoning_content", None)
                if reasoning_content:
                    replay_msg["reasoning_content"] = reasoning_content
                oai_messages.append(replay_msg)
                oai_messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": f"Error: {exc}. Please call browser_action again with a valid action.",
                })
            else:
                oai_messages.append({
                    "role": "user",
                    "content": f"Error: {exc}. Please call browser_action with a valid action.",
                })
            prev_msg = None

        except Exception as exc:
            # openai.APIStatusError and similar exceptions cannot be pickled across the
            # multiprocessing boundary (their __init__ requires 'response' and 'body').
            # Convert to ParseError so the task terminates gracefully instead of
            # crashing the subprocess. EXCEPT for unrecoverable auth/billing/ToS
            # errors — those should bubble up immediately so AgentLab marks the
            # config failed (without retrying inside this loop AND inside the
            # outer agentlab `retry()` wrapper, each adding ~4 minutes of pointless
            # 60s sleeps before the sweep finally errors out).
            if isinstance(exc, openai.OpenAIError) and _is_unrecoverable_api_error(exc):
                raise RuntimeError(
                    f"Unrecoverable API error during tool call: {type(exc).__name__}: {exc}"
                ) from None
            raise ParseError(f"API error during tool call ({type(exc).__name__}): {exc}") from None

    raise last_exc or ParseError("Tool-call retries exhausted.")


def parse_react_action_response(response: str | None, action_set: bgym.HighLevelActionSet) -> dict:
    if not isinstance(response, str):
        raise ParseError(
            f"Expected a string LLM response inside assistant content, got {type(response).__name__}."
        )
    if not response.strip():
        raise ParseError("Assistant content was empty.")

    try:
        parsed = parse_html_tags_raise(
            response,
            keys=["action"],
            optional_keys=["think"],
            merge_multiple=True,
        )
        action = parsed["action"].strip()
        think = parsed.get("think")
        if think is None:
            think = response.split("<action>", 1)[0].strip()
    except ParseError as exc:
        action = _first_valid_action_candidate(response, action_set)
        if action is None:
            raise exc
        think = response[: response.find(action)].strip()

    if not action:
        raise ParseError("Missing action text inside <action>...</action>.")

    try:
        action_set.to_python_code(action)
    except Exception as exc:
        raise ParseError(
            f"Error while parsing action: {exc}\nMake sure the action is exactly one valid BrowserGym action."
        ) from exc

    return {"reasoning": think.strip(), "action": action}


def _render_current_task_trace(step: TaskTranscriptStep) -> str:
    error_text = step.last_action_error or "None"
    return (
        f"Step {step.step}: URL={step.url} | Title={step.title} | "
        f"last_action={step.last_action or 'None'} | error={error_text}\n"
        f"<think>\n{step.reasoning}\n</think>\n"
        f"<action>\n{step.action}\n</action>"
    )


def _is_compact_history() -> bool:
    """Compact prior rendering: ONLY (instruction + ordered action list) per
    prior task, no URL/title/axtree/reasoning. Toggled by ICCL_COMPACT_HISTORY=1
    env var. Used for fewshot-style runs that pass examples as a single
    block of references rather than full agent trajectories."""
    import os
    return os.environ.get("ICCL_COMPACT_HISTORY", "").lower() in ("1", "true", "yes")


def _render_history_step(step: TaskTranscriptStep) -> str:
    import os as _os
    if _is_compact_history():
        return f"  {step.step}. {step.action}"
    drop_ax = _os.environ.get("ICCL_HISTORY_DROP_AXTREE", "").lower() in ("1", "true", "yes")
    drop_re = _os.environ.get("ICCL_HISTORY_DROP_REASONING", "").lower() in ("1", "true", "yes")
    parts = [
        f"Step {step.step}:",
        f"URL: {step.url}",
        f"Title: {step.title}",
    ]
    ax_txt = (step.history_axtree_txt or "").strip()
    if not drop_ax and ax_txt:
        parts.append(f"AXTree snippet:\n{ax_txt}")
    if not drop_re:
        parts.append(f"<think>\n{step.reasoning}\n</think>")
    parts.append(f"<action>\n{step.action}\n</action>")
    return "\n".join(parts)


def render_task_transcript(record: TaskTranscriptRecord, display_index: int) -> str:
    if _is_compact_history():
        lines = [
            f"## Example [{display_index}]",
            f"Instruction: {record.instruction or 'None'}",
            "Action sequence:",
        ]
        if not record.steps:
            lines.append("  (none)")
        else:
            for step in record.steps:
                lines.append(_render_history_step(step))
        lines.append("---")
        return "\n".join(lines)
    lines = [
        f"## Previous Task [{display_index}]",
        "",
        f"Instruction: {record.instruction or 'None'}",
        "",
        "Trajectory:",
    ]
    if not record.steps:
        lines.append("No recorded steps.")
    else:
        for step in record.steps:
            lines.extend(["", _render_history_step(step)])
    lines.extend(["", "---"])
    return "\n".join(lines)


def render_history_context(records: list[TaskTranscriptRecord]) -> str:
    if not records:
        return "No previous tasks."
    return "\n\n".join(
        render_task_transcript(record, display_index=index)
        for index, record in enumerate(records, start=1)
    )


_SYSTEM_PROMPT_BODY = """You are a helpful assistant taking care of something in the user's browser on their behalf — shopping, managing orders, handling returns, and similar errands. You can see the page and interact with it just like they would.

Here's what you can do:
{action_description}

On every turn you'll see the current page as an accessibility tree — the interactive elements with their IDs and labels. Read what's actually in front of you, think it through, then pick one action.

A few things to keep in mind:
- Element IDs are specific to each page. Don't reuse an ID you saw on an earlier page — always look it up on the current page.
- One action per turn.
- Nothing wraps up on its own. Placing an order, cancelling one, or filing an after-sales request does not end the conversation — you decide when the user's request has been fully taken care of, then call submit() to hand control back. You can optionally pass a short note, e.g. submit("ordered the kettle, the 400ml server, and the filters"). If a single request needs multiple orders, a cancel followed by a new order, or some other multi-step route, just take it — only submit once everything they asked for is really done.
- report_infeasible(reason) is for the rare case where what they asked for genuinely cannot be done on this site (e.g. the product they want simply isn't sold here). It is not a way to say "I'm done" — use submit() for that.
"""


_SYSTEM_PROMPT_TEXT_REACT_FOOTER = """
Respond in this exact format:
<think>
your reasoning about what to do next
</think>
<action>
your_action_here
</action>
"""


_SYSTEM_PROMPT_TOOL_CALLING_FOOTER = """
Call the `browser_action` tool exactly once per turn. Put your step-by-step reasoning in the tool's `think` argument and the single BrowserGym action call (e.g. `click('42')`) in the tool's `action` argument. Do not wrap your reasoning in `<think>` tags or repeat it in the message text — the tool arguments are the only channel that is read.
"""


def _iccl_system_prompt_prepend() -> str:
    """Read prepend block from ICCL_SYSTEM_PROMPT_PREPEND_FILE env var path,
    if set. Used to inject OvOSkills-style learned skill libraries (or any
    static reference text) into the system prompt head, shared across all
    steps of every task. Returns empty string when env var is unset/missing."""
    import os
    p = os.environ.get("ICCL_SYSTEM_PROMPT_PREPEND_FILE", "").strip()
    if not p or not os.path.isfile(p):
        return ""
    try:
        return open(p, encoding="utf-8").read().strip()
    except Exception:
        return ""


def build_system_prompt(action_description: str, *, use_tool_calling: bool = False) -> str:
    body = _SYSTEM_PROMPT_BODY.format(action_description=action_description)
    footer = (
        _SYSTEM_PROMPT_TOOL_CALLING_FOOTER
        if use_tool_calling
        else _SYSTEM_PROMPT_TEXT_REACT_FOOTER
    )
    prepend = _iccl_system_prompt_prepend()
    if prepend:
        return prepend + "\n\n" + body + footer
    return body + footer


def build_current_task_prompt(
    obs: dict,
    current_task_trace: list[TaskTranscriptStep],
    history_text: str,
) -> str:
    error_text = obs["last_action_error"] or "None"
    current_trace = (
        "\n\n".join(_render_current_task_trace(step) for step in current_task_trace)
        if current_task_trace
        else "No previous steps in this task."
    )
    return f"""# Context (History)
{history_text}

# Current Task Instruction
{obs["goal_text"]}

# Current Task State
Current page:
- URL: {obs["url"]}
- Title: {obs["title"]}

Last environment feedback:
- last_action: {obs["last_action"] or "None"}
- last_action_error: {error_text}

Current task trajectory:
{current_trace}

Current AXTree:
{obs["axtree_txt"]}

Current pruned HTML:
{obs["pruned_html"]}
"""


def _count_prompt_tokens(system_prompt: str, user_prompt: str) -> int:
    return count_tokens(f"{system_prompt}\n{user_prompt}", model=TOKEN_COUNT_MODEL)


def _selected_history_records(
    task_history: list[TaskTranscriptRecord],
    history_policy: str,
    history_k: int | None,
) -> list[TaskTranscriptRecord]:
    if history_policy == "iso":
        if history_k is not None and history_k > 0:
            _ICCL_LOGGER.warning(
                "history_policy='iso' but history_k=%d was supplied; k is ignored under ISO. "
                "Set HISTORY_POLICY=k explicitly if you meant to use history.",
                history_k,
            )
        return []
    if history_policy == "full":
        return list(task_history)
    if history_policy == "k":
        if history_k is None or history_k <= 0:
            return []
        return list(task_history[-history_k:])
    raise ValueError(f"Unsupported history_policy={history_policy!r}.")


def fit_history_to_prompt(
    *,
    task_history: list[TaskTranscriptRecord],
    history_policy: str,
    history_k: int | None,
    system_prompt: str,
    obs: dict,
    current_task_trace: list[TaskTranscriptStep],
    prompt_input_limit: int | None,
) -> HistorySelection:
    retained_records = copy.deepcopy(_selected_history_records(task_history, history_policy, history_k))
    requested_tasks = len(retained_records)
    dropped_tasks = 0
    truncated_steps = 0

    def render_and_count(records: list[TaskTranscriptRecord]) -> tuple[str, int]:
        history_text = render_history_context(records)
        user_prompt = build_current_task_prompt(
            obs=obs,
            current_task_trace=current_task_trace,
            history_text=history_text,
        )
        return history_text, _count_prompt_tokens(system_prompt, user_prompt)

    history_text, prompt_tokens = render_and_count(retained_records)

    while (
        prompt_input_limit is not None
        and retained_records
        and prompt_tokens > prompt_input_limit
        and len(retained_records) > 1
    ):
        retained_records = retained_records[1:]
        dropped_tasks += 1
        history_text, prompt_tokens = render_and_count(retained_records)

    if prompt_input_limit is not None and retained_records and prompt_tokens > prompt_input_limit:
        first_record = retained_records[0]
        while first_record.steps and prompt_tokens > prompt_input_limit:
            first_record.steps = first_record.steps[1:]
            truncated_steps += 1
            history_text, prompt_tokens = render_and_count(retained_records)

        if prompt_tokens > prompt_input_limit:
            retained_records = []
            dropped_tasks += 1
            history_text, prompt_tokens = render_and_count(retained_records)

    return HistorySelection(
        history_text=history_text,
        retained_records=retained_records,
        requested_tasks=requested_tasks,
        dropped_tasks=dropped_tasks,
        truncated_steps=truncated_steps,
        prompt_input_tokens=prompt_tokens,
        prompt_input_limit=prompt_input_limit,
    )


@dataclass
class CWBContextualGroundedAgentArgs(AgentArgs):
    agent_name: str | None = None
    model_key: str = DEFAULT_MODEL_KEY
    chat_model_args: BaseModelArgs | None = None
    max_retry: int = 3
    action_set_args: bgym.HighLevelActionSetArgs | None = None
    # Memory strategy + its (raw-history) hyperparameters. Non-raw
    # baselines (rolling_summary, rag, difficulty_gated_rag) read their knobs from
    # `memory_options`. Keeping `history_policy` / `history_k` at the top
    # level preserves CLI / sweep-script backward compatibility.
    memory_strategy: str = "raw_history"
    memory_options: dict = field(default_factory=dict)
    history_policy: str = "k"
    history_k: int = DEFAULT_HISTORY_K
    history_axtree_max_lines: int = DEFAULT_HISTORY_AXTREE_MAX_LINES
    current_task_trace_window: int = DEFAULT_CURRENT_TASK_TRACE_WINDOW
    prompt_token_margin: int = DEFAULT_PROMPT_TOKEN_MARGIN
    # Decoding temperature for the agent's chat model. Default 0 (paper main
    # results); raised for temperature ablation studies.
    temperature: float = 0.0

    def __post_init__(self):
        self.chat_model_args = resolve_chat_model_args(
            self.model_key, self.chat_model_args, temperature=self.temperature
        )
        if self.action_set_args is None:
            self.action_set_args = copy.deepcopy(DEFAULT_ACTION_SET_ARGS)
        if self.agent_name is None:
            model_name = self.chat_model_args.model_name.replace("/", "_")
            self.agent_name = f"{self.__class__.__name__}-{model_name}"

    def set_benchmark(self, benchmark: bgym.Benchmark, demo_mode: bool):
        self.action_set_args = copy.deepcopy(benchmark.high_level_action_set_args)
        if demo_mode:
            self.action_set_args.demo_mode = "all_blue"

    def set_reproducibility_mode(self):
        self.chat_model_args.temperature = 0

    def prepare(self):
        return self.chat_model_args.prepare_server()

    def close(self):
        return self.chat_model_args.close_server()

    def make_agent(self) -> bgym.Agent:
        return CWBContextualGroundedAgent(
            chat_model_args=copy.deepcopy(self.chat_model_args),
            action_set_args=copy.deepcopy(self.action_set_args),
            max_retry=self.max_retry,
            memory_strategy=self.memory_strategy,
            memory_options=copy.deepcopy(self.memory_options or {}),
            history_policy=self.history_policy,
            history_k=self.history_k,
            history_axtree_max_lines=self.history_axtree_max_lines,
            current_task_trace_window=self.current_task_trace_window,
            prompt_token_margin=self.prompt_token_margin,
        )


def _build_memory_strategy(
    *,
    memory_strategy: str,
    memory_options: dict,
    chat,
    model_name: str,
    history_policy: str,
    history_k: int,
) -> MemoryStrategy:
    """Construct a `MemoryStrategy` from agent-args fields.

    Unification convention so a single sweep config (iso + several k values)
    yields directly comparable runs across all three strategies:

      * `history_policy="iso"` → ALWAYS returns the empty raw_history memory,
         regardless of `memory_strategy`. "No memory" is the same null
         condition for every strategy, so we don't waste an LLM/embedding
         call to materialize an unused buffer.

      * For non-iso conditions, the strategy's main hyperparameter defaults
         to `history_k`:
            raw_history.history_k       = history_k
            rolling_summary.buffer_size = history_k  (= "keep last k summaries")
            rag.top_k                   = history_k  (= "retrieve top-k of all priors")
            difficulty_gated_rag.top_k  = history_k  (= hard tasks retrieve top-k priors)
            injected_overlap.top_k      = history_k  (= inject k overlap-ranked priors)
         `memory_options` overrides win, so users can decouple if needed
         (e.g. RAG with a small top_k=3 regardless of swept k).
    """
    name = (memory_strategy or "raw_history").lower()
    if history_policy == "iso":
        return RawHistoryMemory(history_policy="iso", history_k=0)
    if name == "raw_history":
        return RawHistoryMemory(history_policy=history_policy, history_k=history_k)
    if name == "rolling_summary":
        return RollingSummaryMemory(
            chat=chat,
            model_name=model_name,
            buffer_size=int(memory_options.get("buffer_size", history_k)),
            # 1000 ≫ 50 by design: thinking-mode models (Qwen3.5, DeepSeek-R1)
            # bill internal reasoning against max_tokens; observed to need
            # 200–800 reasoning tokens per call. The summary is still bounded
            # to 1 line in `_extract_summary_text`.
            summary_max_tokens=int(memory_options.get("summary_max_tokens", 4000)),
            summary_temperature=float(memory_options.get("summary_temperature", 0.0)),
            strict=bool(memory_options.get("strict", True)),
        )
    if name == "rag":
        return RAGMemory(
            embedding_model=memory_options.get("embedding_model", "BAAI/bge-small-en-v1.5"),
            top_k=int(memory_options.get("top_k", history_k)),
            strict=bool(memory_options.get("strict", True)),
        )
    if name == "difficulty_gated_rag":
        return DifficultyGatedRAGMemory(
            chat=chat,
            model_name=model_name,
            embedding_model=memory_options.get("embedding_model", "BAAI/bge-small-en-v1.5"),
            top_k=int(memory_options.get("top_k", history_k)),
            strict=bool(memory_options.get("strict", True)),
            gate_max_tokens=int(memory_options.get("gate_max_tokens", 8)),
            gate_temperature=float(memory_options.get("gate_temperature", 0.0)),
            gate_retries=int(memory_options.get("gate_retries", 1)),
            default_decision=str(memory_options.get("default_decision", "hard")).lower(),
        )
    if name == "injected_overlap":
        corpus_path = memory_options.get("corpus_path")
        if not corpus_path:
            raise ValueError(
                "memory_strategy='injected_overlap' requires "
                "memory_options.corpus_path (build it with "
                "scripts/build_intervention_corpus.py first)."
            )
        return InjectedOverlapMemory(
            corpus_path=str(corpus_path),
            selection=str(memory_options.get("selection", "max_overlap")),
            top_k=int(memory_options.get("top_k", history_k)),
            seed=int(memory_options.get("seed", 0)),
        )
    raise ValueError(
        f"Unknown memory_strategy={memory_strategy!r}. "
        "Choose one of: raw_history, rolling_summary, rag, "
        "difficulty_gated_rag, injected_overlap."
    )


class CWBContextualGroundedAgent(Agent):
    def __init__(
        self,
        chat_model_args: BaseModelArgs,
        action_set_args: bgym.HighLevelActionSetArgs,
        max_retry: int,
        history_policy: str,
        history_k: int,
        history_axtree_max_lines: int,
        current_task_trace_window: int,
        prompt_token_margin: int,
        memory_strategy: str = "raw_history",
        memory_options: dict | None = None,
    ):
        self.chat = chat_model_args.make_model()
        self.chat_model_args = chat_model_args
        self.action_set_args = copy.deepcopy(action_set_args)
        self.action_set = self.action_set_args.make_action_set()
        self.max_retry = max_retry
        self.history_policy = history_policy
        self.history_k = history_k
        self.history_axtree_max_lines = history_axtree_max_lines
        self.current_task_trace_window = current_task_trace_window
        self.prompt_token_margin = max(prompt_token_margin, 0)
        self._use_tool_calling = _model_uses_tool_calling(chat_model_args.model_name)
        self.memory_strategy_name = memory_strategy
        self.memory: MemoryStrategy = _build_memory_strategy(
            memory_strategy=memory_strategy,
            memory_options=memory_options or {},
            chat=self.chat,
            model_name=chat_model_args.model_name,
            history_policy=history_policy,
            history_k=history_k,
        )
        # `task_history` is exposed as a property below — for raw_history it
        # aliases the strategy's storage so existing tests / tools that
        # mutate `agent.task_history` directly continue to drive the agent's
        # actual memory. For other strategies it is an inert mirror updated
        # in `complete_task()` (kept for log-format backward compatibility).
        self._task_history_compat: list[TaskTranscriptRecord] = []
        self.task_counter = 0
        self.reset(seed=None)

    @property
    def task_history(self) -> list:
        if isinstance(self.memory, RawHistoryMemory):
            return self.memory.task_history
        return self._task_history_compat

    @task_history.setter
    def task_history(self, value: list) -> None:
        if isinstance(self.memory, RawHistoryMemory):
            self.memory.task_history = list(value)
        else:
            self._task_history_compat = list(value)

    def reset(self, seed=None):
        self.seed = seed
        self.current_instruction = ""
        self.step_records: list[TaskTranscriptStep] = []

    def obs_preprocessor(self, obs: dict) -> dict:
        processed = super().obs_preprocessor(obs)
        return compact_contextual_observation(
            raw_obs=obs,
            processed_obs=processed,
            history_axtree_max_lines=self.history_axtree_max_lines,
        )

    def start_task(self, instruction: str) -> None:
        self.current_instruction = instruction
        self.step_records = []

    def _prompt_input_limit(self) -> int | None:
        max_input_tokens = getattr(self.chat_model_args, "max_input_tokens", None)
        if not max_input_tokens:
            return None
        return max(1, int(max_input_tokens) - self.prompt_token_margin)

    @cost_tracker_decorator
    def get_action(self, obs: Any) -> tuple[str, dict]:
        action_description = self.action_set.describe(with_long_description=False)
        system_prompt_text = build_system_prompt(
            action_description,
            use_tool_calling=self._use_tool_calling,
        )
        current_task_trace = self.step_records[-self.current_task_trace_window :]

        # Token counter that closes over system_prompt + obs + current trace
        # so the memory strategy can iteratively shrink its rendering to fit.
        def _prompt_token_counter(history_text: str) -> int:
            user_prompt = build_current_task_prompt(
                obs=obs,
                current_task_trace=current_task_trace,
                history_text=history_text,
            )
            return _count_prompt_tokens(system_prompt_text, user_prompt)

        memory_rendering: MemoryRendering = self.memory.fit_for_prompt(
            current_instruction=self.current_instruction,
            prompt_token_counter=_prompt_token_counter,
            prompt_input_limit=self._prompt_input_limit(),
        )

        system_prompt = SystemMessage(system_prompt_text)
        human_prompt = HumanMessage(
            build_current_task_prompt(
                obs=obs,
                current_task_trace=current_task_trace,
                history_text=memory_rendering.text,
            )
        )
        chat_messages = Discussion([system_prompt, human_prompt])

        tool_usage: dict = {}
        try:
            if self._use_tool_calling:
                answer, tool_usage = _call_with_tool_use(
                    chat_model=self.chat,
                    model_name=self.chat_model_args.model_name,
                    messages=chat_messages,
                    action_set=self.action_set,
                    max_retry=self.max_retry,
                )
                busted_retry = 0
                n_retry = 0
            else:
                answer = retry(
                    self.chat,
                    chat_messages,
                    n_retry=self.max_retry,
                    parser=lambda response: parse_react_action_response(response, self.action_set),
                )
                busted_retry = 0
                n_retry = int((len(chat_messages) - 3) / 2)
            action = answer["action"]
            think = answer.get("reasoning", "")
        except ParseError as exc:
            action = 'report_infeasible("Agent response could not be parsed.")'
            think = str(exc)
            busted_retry = 1
            n_retry = self.max_retry

        self.step_records.append(
            TaskTranscriptStep(
                step=len(self.step_records) + 1,
                url=obs.get("url", ""),
                title=obs.get("title", ""),
                history_axtree_txt=obs.get("history_axtree_txt", ""),
                reasoning=think,
                action=action,
                last_action=obs.get("last_action", ""),
                last_action_error=obs.get("last_action_error", ""),
            )
        )

        stats = self.chat.get_stats()
        if tool_usage:
            stats.update(tool_usage)
        stats.update(
            {
                "n_retry": n_retry,
                "busted_retry": busted_retry,
                "prompt_length": len(chat_messages),
                "response_length": len(think or ""),
                "prompt_input_tokens": memory_rendering.prompt_input_tokens,
                "prompt_input_limit": memory_rendering.prompt_input_limit,
                "memory_strategy": self.memory_strategy_name,
                "history_policy": self.history_policy,
                "history_label": history_policy_label(self.history_policy, self.history_k),
                "history_k": self.history_k,
                "action_protocol": _action_protocol_label(self._use_tool_calling),
                "history_requested_tasks": memory_rendering.requested_records,
                "actual_retained_tasks": memory_rendering.retained_records,
                "dropped_history_tasks": memory_rendering.dropped_records,
                "truncated_history_steps": memory_rendering.truncated_records,
            }
        )

        return (
            action,
            AgentInfo(
                think=think,
                chat_messages=chat_messages,
                stats=stats,
                extra_info={
                    "chat_model_args": asdict(self.chat_model_args),
                    "memory_strategy": self.memory_strategy_name,
                    "memory_metadata": memory_rendering.metadata,
                    "memory_rendering": {
                        "requested_records": memory_rendering.requested_records,
                        "retained_records": memory_rendering.retained_records,
                        "dropped_records": memory_rendering.dropped_records,
                        "truncated_records": memory_rendering.truncated_records,
                        "prompt_input_tokens": memory_rendering.prompt_input_tokens,
                        "prompt_input_limit": memory_rendering.prompt_input_limit,
                    },
                },
            ),
        )

    def complete_task(self) -> TaskTranscriptRecord:
        self.task_counter += 1
        record = TaskTranscriptRecord(
            instruction=self.current_instruction,
            steps=copy.deepcopy(self.step_records),
        )
        # Strategy-side update (raw_history just stores; rolling_summary
        # triggers an LLM call here; rag triggers an embedding call).
        # For raw_history this single call also populates `agent.task_history`
        # because the property aliases to memory.task_history. For other
        # strategies, the property's compat mirror is updated separately.
        #
        # Errors are intentionally allowed to propagate. Each strategy honors
        # a `strict` flag (default True) — when strict, the strategy raises
        # so the run fails loud rather than silently writing placeholder /
        # empty memory entries. Pass strict=False via memory_options to
        # opt into degradation tolerance.
        self.memory.update(record)
        if not isinstance(self.memory, RawHistoryMemory):
            self._task_history_compat.append(record)
        return record
