"""ICCL agent that carries over raw per-task transcripts across tasks."""

from __future__ import annotations

import copy
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any

_ICCL_LOGGER = logging.getLogger(__name__)

import bgym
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
from agentlab.llm.tracking import cost_tracker_decorator

from cwb.agentlab.agents.memory import (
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


# Qwen3.5-A3B is a thinking model, but Qwen's docs state it does not support
# Qwen3's /think or /no_think controls. OpenRouter also routes requests by
# requested feature support, so forcing a function-specific tool_choice can
# eliminate all available endpoints. Keep Qwen on the text ReAct protocol.
_TEXT_REACT_MODEL_PREFIXES = frozenset({"qwen/"})
_TOOL_CALLING_MODEL_PREFIXES = frozenset({"deepseek/", "meta-llama/", "microsoft/"})


def _model_uses_text_react(model_name: str) -> bool:
    return any(model_name.lower().startswith(p) for p in _TEXT_REACT_MODEL_PREFIXES)


def _model_uses_tool_calling(model_name: str) -> bool:
    if _model_uses_text_react(model_name):
        return False
    return any(model_name.lower().startswith(p) for p in _TOOL_CALLING_MODEL_PREFIXES)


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


def _call_with_tool_use(
    *,
    chat_model,
    model_name: str,
    messages: Discussion,
    action_set: bgym.HighLevelActionSet,
    max_retry: int,
) -> tuple[dict, dict]:
    """Call the model via tool-calling API. Returns (answer_dict, usage_dict).

    Uses ``tool_choice="required"`` rather than the function-name form
    ``{"type": "function", "function": {"name": ...}}``. The named-function
    variant is officially supported by ``api.deepseek.com`` but is reported
    as flaky on third-party hosts (incl. several OpenRouter DeepSeek
    routes), and OpenRouter's provider-routing filter narrows endpoints
    based on declared tool-use support — ``"required"`` is the most
    portable form and is equivalent here because we ship a single tool.
    See https://api-docs.deepseek.com/guides/function_calling and
    https://openrouter.ai/docs/guides/routing/provider-selection.
    """
    client = chat_model.client
    oai_messages: list[dict] = list(messages.to_openai())

    last_exc: ParseError | None = None
    usage: dict = {}
    prev_msg = None

    for attempt in range(max_retry + 1):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=oai_messages,
                tools=[_BROWSER_ACTION_TOOL],
                tool_choice="required",
            )
            if resp.usage:
                usage = {
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                }
            msg = resp.choices[0].message
            prev_msg = msg

            if not msg.tool_calls:
                raise ParseError("Model returned no tool call.")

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
                oai_messages.append({
                    "role": "assistant",
                    "content": prev_msg.content,
                    "tool_calls": [{
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }],
                })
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
            # crashing the subprocess.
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


def _render_history_step(step: TaskTranscriptStep) -> str:
    return (
        f"Step {step.step}:\n"
        f"URL: {step.url}\n"
        f"Title: {step.title}\n"
        f"AXTree snippet:\n{step.history_axtree_txt or 'None'}\n"
        f"<think>\n{step.reasoning}\n</think>\n"
        f"<action>\n{step.action}\n</action>"
    )


def render_task_transcript(record: TaskTranscriptRecord, display_index: int) -> str:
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


def build_system_prompt(action_description: str, *, use_tool_calling: bool = False) -> str:
    body = _SYSTEM_PROMPT_BODY.format(action_description=action_description)
    footer = (
        _SYSTEM_PROMPT_TOOL_CALLING_FOOTER
        if use_tool_calling
        else _SYSTEM_PROMPT_TEXT_REACT_FOOTER
    )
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
    # Memory strategy + its (raw-history) hyperparameters. The two new
    # baselines (rolling_summary, rag) read their own knobs from
    # `memory_options`. Keeping `history_policy` / `history_k` at the top
    # level preserves CLI / sweep-script backward compatibility.
    memory_strategy: str = "raw_history"   # raw_history | rolling_summary | rag
    memory_options: dict = field(default_factory=dict)
    history_policy: str = "k"
    history_k: int = DEFAULT_HISTORY_K
    history_axtree_max_lines: int = DEFAULT_HISTORY_AXTREE_MAX_LINES
    current_task_trace_window: int = DEFAULT_CURRENT_TASK_TRACE_WINDOW
    prompt_token_margin: int = DEFAULT_PROMPT_TOKEN_MARGIN

    def __post_init__(self):
        self.chat_model_args = resolve_chat_model_args(self.model_key, self.chat_model_args)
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
            raw_history.history_k = history_k
            rolling_summary.buffer_size = history_k        (= "keep last k summaries")
            rag.top_k                  = history_k        (= "retrieve top-k of all priors")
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
    raise ValueError(
        f"Unknown memory_strategy={memory_strategy!r}. "
        "Choose one of: raw_history, rolling_summary, rag."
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
