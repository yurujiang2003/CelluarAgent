"""Rolling LLM-summary memory (MemGPT-lite).

After each task completes, the LLM produces a short (≤50 token) summary
of what was asked, what was done, and the outcome. A FIFO buffer of the
last N summaries is injected into the user prompt as a "Prior Task Log"
block.

Reference:
    MemGPT (Packer, Wooders, Lin, Patil, Alon, González, 2023)
    arXiv:2310.08560
    https://github.com/cpacker/MemGPT (now https://github.com/letta-ai/letta)

Departures from MemGPT proper (kept intentionally simple, like the
literature recommends as a "lite" baseline):
    * No working/archival tier — just one rolling summary buffer.
    * No self-edit tools — the agent cannot read or rewrite memory.
    * No recency / importance scoring — pure FIFO.

The same chat model that drives the agent is used for summarization, so
no model heterogeneity is introduced. Both Gemini and Qwen support plain
text completion via the OpenAI-compatible API used here.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from agentlab.llm import tracking as llm_tracking

from .base import MemoryRendering, MemoryStrategy, PromptTokenCounter

# Strips <think>...</think> blocks emitted by thinking-mode models (Qwen3.5,
# DeepSeek-R1 family) when their reasoning leaks into `content` instead of
# the dedicated `reasoning_content` channel.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def _token_usage_from_response(resp, chat) -> dict:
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
            input_tokens * float(getattr(chat, "input_cost", 0.0) or 0.0)
            + output_tokens * float(getattr(chat, "output_cost", 0.0) or 0.0)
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


def _add_usage(total: dict, usage: dict) -> None:
    for key in ("input_tokens", "output_tokens", "total_tokens", "cost", "n_api_calls"):
        total[key] = total.get(key, 0) + usage.get(key, 0)


def _extract_summary_text(raw: str | None) -> str:
    """Pull a clean ≤1-line summary out of a possibly thinking-mode response."""
    if not raw:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        return ""
    # First non-empty line is the summary; rest is bonus filler we discard.
    for line in cleaned.splitlines():
        line = line.strip()
        if line:
            return line
    return ""

_LOGGER = logging.getLogger(__name__)


_SUMMARY_SYSTEM_PROMPT = (
    "/no_think\n"  # Soft switch honored by Qwen3-family routes; harmless on others.
    "You are a memory-compression module for a web-agent. Your job is to "
    "summarize a completed task into AT MOST 50 tokens of natural language "
    "so a future agent can quickly recall what happened.\n"
    "\n"
    "Cover: (a) what the user asked, (b) the key action(s) the agent took, "
    "(c) whether the task ended successfully, and (d) any transferable "
    "lesson worth remembering. Skip filler. Do not include UI element IDs. "
    "Output ONLY the summary text — no preamble, no markdown, no quotes. "
    "Do NOT think out loud — produce the summary directly."
)


def _format_actions_for_summary(steps: list, max_actions: int = 12) -> str:
    if not steps:
        return "(no actions recorded)"
    actions = [getattr(s, "action", "") or "" for s in steps[:max_actions]]
    actions = [a for a in actions if a]
    if not actions:
        return "(no actions recorded)"
    head = "; ".join(actions)
    if len(steps) > max_actions:
        head += f"; ... ({len(steps) - max_actions} more steps)"
    return head


def _build_summary_user_prompt(record) -> str:
    instruction = (getattr(record, "instruction", "") or "").strip() or "(unknown task)"
    actions = _format_actions_for_summary(getattr(record, "steps", []))
    last_step = record.steps[-1] if getattr(record, "steps", None) else None
    last_action = (getattr(last_step, "action", "") if last_step else "") or "(none)"
    last_error = (getattr(last_step, "last_action_error", "") if last_step else "") or "none"
    n_steps = len(getattr(record, "steps", []) or [])
    return (
        f"Task instruction:\n{instruction}\n\n"
        f"Action sequence ({n_steps} steps):\n{actions}\n\n"
        f"Final action: {last_action}\n"
        f"Final error: {last_error}\n\n"
        "Now write the ≤50-token summary."
    )


@dataclass
class RollingSummaryMemory:
    """FIFO buffer of LLM-generated short summaries."""

    chat: Any                          # callable chat model (agentlab BaseModel-like)
    model_name: str                    # passed to client.chat.completions.create
    buffer_size: int = 20              # N — max retained summaries
    # Generation cap. Default chosen to accommodate "thinking" models (Qwen3.5,
    # DeepSeek, etc.) whose internal reasoning tokens are billed against
    # max_tokens — observed to need 200–800 reasoning tokens per call, so 1000
    # leaves comfortable headroom for the actual summary. Output is still
    # bounded by (a) the system prompt's explicit ≤50-token request and
    # (b) parsing only the first non-empty line in `_extract_summary_text`.
    summary_max_tokens: int = 4000
    summary_temperature: float = 0.0   # deterministic summaries
    summary_max_retries: int = 2       # retry on empty content, doubling max_tokens
    strict: bool = True                # raise on summary failure instead of placeholder
    name: str = "rolling_summary"

    def __post_init__(self) -> None:
        # Each entry: {"task_index": int, "summary": str, "ok": bool}
        self._summaries: list[dict] = []
        self._task_counter: int = 0
        self._n_failures: int = 0
        # Persist-on-disk hook: runner reads this after each `update()`
        # and writes it into the just-finished task's task_result.json.
        # Keeps the LLM-generated summaries inspectable post-hoc.
        self.last_update_metadata: dict | None = None
        self._last_summary_usage: dict = {}
        # Validate the chat-model API surface at construction time so an
        # unsuitable wrapper fails loud here, not silently mid-run.
        client = getattr(self.chat, "client", None)
        if client is None or not callable(
            getattr(getattr(getattr(client, "chat", None), "completions", None),
                    "create", None)
        ):
            raise RuntimeError(
                "RollingSummaryMemory requires a chat model that exposes "
                "`.client.chat.completions.create(...)` (the OpenAI-compatible "
                "endpoint used by AgentLab's `BaseModel` wrappers). Got chat="
                f"{type(self.chat).__name__} with client="
                f"{type(client).__name__ if client is not None else 'None'}."
            )

    # --- MemoryStrategy ---

    def update(self, record) -> None:
        self._task_counter += 1
        ok = True
        try:
            raw = self._summarize(record)
            summary = _extract_summary_text(raw)
            if not summary:
                # finish_reason="length" with content=None happens when a
                # thinking-mode model burns the entire token budget on
                # invisible reasoning. Treat as a failure so the user sees
                # it (in strict mode) or at least gets a clear placeholder.
                raise RuntimeError(
                    "Summarizer returned empty content (likely thinking-mode "
                    "exhausted summary_max_tokens before producing output). "
                    "Increase summary_max_tokens."
                )
        except Exception as exc:
            self._n_failures += 1
            if self.strict:
                raise RuntimeError(
                    f"RollingSummaryMemory.summarize failed for task "
                    f"#{self._task_counter}: {exc}. Pass strict=False to "
                    "fall back to placeholder summaries (NOT recommended for "
                    "reportable runs)."
                ) from exc
            _LOGGER.warning(
                "RollingSummaryMemory: summarization failed (%s); using placeholder.",
                exc,
            )
            summary = "[summary unavailable due to LLM error]"
            ok = False
        entry = {
            "task_index": self._task_counter,
            "summary": summary,
            "ok": ok,
        }
        self._summaries.append(entry)
        if len(self._summaries) > self.buffer_size:
            self._summaries = self._summaries[-self.buffer_size:]
        self.last_update_metadata = {
            "task_index": self._task_counter,
            "summary_text": summary,
            "summary_ok": ok,
            "buffer_size_after": len(self._summaries),
            "n_failures_total": self._n_failures,
            "summarizer_model": self.model_name,
            "summary_max_tokens": self.summary_max_tokens,
            **self._last_summary_usage,
        }

    def fit_for_prompt(
        self,
        *,
        current_instruction: str,
        prompt_token_counter: PromptTokenCounter,
        prompt_input_limit: int | None,
    ) -> MemoryRendering:
        text = self._render(self._summaries)
        tokens = prompt_token_counter(text)
        retained = list(self._summaries)
        dropped = 0

        # Defensive token-budget fitting: drop oldest summaries one at a time
        # until we fit. Summaries are tiny (~50 tokens each) so this almost
        # never triggers, but it preserves the contract with the agent.
        while (
            prompt_input_limit is not None
            and retained
            and tokens > prompt_input_limit
        ):
            retained = retained[1:]
            dropped += 1
            text = self._render(retained)
            tokens = prompt_token_counter(text)

        return MemoryRendering(
            text=text,
            requested_records=len(self._summaries),
            retained_records=len(retained),
            dropped_records=dropped,
            truncated_records=0,
            prompt_input_tokens=tokens,
            prompt_input_limit=prompt_input_limit,
            metadata={
                "buffer_size": self.buffer_size,
                "task_counter": self._task_counter,
                "summarizer_model": self.model_name,
                "n_summary_failures": self._n_failures,
                "n_placeholders_in_buffer": sum(
                    1 for e in retained if not e.get("ok", True)
                ),
                "strict": self.strict,
            },
        )

    # --- internals ---

    def _summarize(self, record) -> str:
        """LLM call to compress this task into ≤50 tokens.

        Auto-retries on empty content (the main thinking-mode failure mode:
        finish_reason=length with content=None when reasoning tokens exhaust
        the budget). Each retry doubles max_tokens.
        """
        client = getattr(self.chat, "client", None)
        if client is None:
            raise RuntimeError("Chat model has no .client attribute (cannot call API).")
        user_prompt = _build_summary_user_prompt(record)
        budget = self.summary_max_tokens
        last_finish = None
        self._last_summary_usage = {}
        for attempt in range(self.summary_max_retries + 1):
            resp = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.summary_temperature,
                max_tokens=budget,
            )
            usage = _token_usage_from_response(resp, self.chat)
            if usage:
                _add_usage_to_active_tracker(usage)
                _add_usage(self._last_summary_usage, usage)
            content = resp.choices[0].message.content
            last_finish = resp.choices[0].finish_reason
            if content and _extract_summary_text(content):
                return content
            # empty content (or all-think content) → retry with bigger budget
            budget *= 2
            _LOGGER.warning(
                "RollingSummaryMemory: empty content from %s "
                "(finish_reason=%s, attempt %d/%d); retrying with max_tokens=%d.",
                self.model_name, last_finish, attempt + 1,
                self.summary_max_retries + 1, budget,
            )
        # All retries exhausted — return empty so the caller's error path runs.
        return ""

    @staticmethod
    def _render(summaries: list[dict]) -> str:
        if not summaries:
            return "No prior tasks."
        lines = ["## Prior Task Log (rolling summaries)", ""]
        for entry in summaries:
            lines.append(f"[Task {entry['task_index']}] {entry['summary']}")
        lines.append("")
        lines.append("---")
        return "\n".join(lines)
