"""Difficulty-gated RAG memory.

Before each task, the same chat model classifies the instruction with neutral
A/B route labels. Route B tasks receive a small RAG context; route A tasks
receive no history.
The RAG index is still updated after every completed task so future hard tasks
can retrieve from all prior experience.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from agentlab.llm import tracking as llm_tracking

from .base import MemoryRendering, PromptTokenCounter
from .rag import RAGMemory, _strip_env_boilerplate

_LOGGER = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

_GATE_SYSTEM_PROMPT = (
    "You are a binary router for web tasks. Return exactly A or B.\n"
    "\n"
    "Choose A when the task can be handled by following the "
    "current instruction and visible site evidence.\n"
    "\n"
    "Choose B when the task requires careful discrimination among similar "
    "records, policies, workflow routes, or prior/current state conflicts "
    "before taking an irreversible action."
)


_DECISION_LABELS = {
    "A": "easy",
    "EASY": "easy",
    "B": "hard",
    "HARD": "hard",
}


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


def _decision_tokens(cleaned: str) -> list[str]:
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if lines:
        last_line = lines[-1].rstrip(".:;").strip()
        if last_line in _DECISION_LABELS:
            return [last_line]
    return re.findall(r"\b(A|B|HARD|EASY)\b", cleaned)


def _parse_gate_decision(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip().upper()
    # Accept exact answers and common one-line variants. A/B are the current
    # neutral route labels; HARD/EASY remain accepted for old tests/results.
    tokens = _decision_tokens(cleaned)
    if not tokens:
        return None
    return _DECISION_LABELS[tokens[0]]


def _parse_gate_decision_from_reasoning(raw: str | None) -> str | None:
    """Extract a gate decision from model reasoning when content is empty.

    Qwen/OpenRouter can return an empty assistant content while putting the
    generated text in ``message.reasoning``. Reasoning often repeats the gate
    rubric, so we prefer the final route mention rather than the first one.
    """
    if not raw:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip().upper()
    tokens = _decision_tokens(cleaned)
    if not tokens:
        return None
    return _DECISION_LABELS[tokens[-1]]


@dataclass
class DifficultyGatedRAGMemory:
    """Use RAG only when the model judges the current task difficult."""

    chat: Any
    model_name: str
    embedding_model: str | None = "BAAI/bge-small-en-v1.5"
    top_k: int = 3
    strict: bool = True
    gate_max_tokens: int = 8
    gate_temperature: float = 0.0
    gate_retries: int = 1
    default_decision: str = "hard"
    name: str = "difficulty_gated_rag"

    def __post_init__(self) -> None:
        self._rag = RAGMemory(
            embedding_model=self.embedding_model,
            top_k=self.top_k,
            strict=self.strict,
        )
        self._active_instruction: str | None = None
        self._active_decision: str | None = None
        self._last_gate_metadata: dict = {}
        self.last_update_metadata: dict | None = None

        if self.default_decision not in {"hard", "easy"}:
            raise ValueError("default_decision must be 'hard' or 'easy'.")
        if self.gate_retries < 0:
            raise ValueError("gate_retries must be non-negative.")
        client = getattr(self.chat, "client", None)
        has_create = callable(
            getattr(getattr(getattr(client, "chat", None), "completions", None),
                    "create", None)
        )
        if self.strict and not has_create:
            raise RuntimeError(
                "DifficultyGatedRAGMemory requires a chat model exposing "
                "`.client.chat.completions.create(...)` in strict mode. "
                "Pass strict=False to use default_decision when gating fails."
            )

    def update(self, record) -> None:
        self._rag.update(record)
        self._active_instruction = None
        self._active_decision = None
        self.last_update_metadata = {
            "rag_update": getattr(self._rag, "last_update_metadata", None),
        }

    def fit_for_prompt(
        self,
        *,
        current_instruction: str,
        prompt_token_counter: PromptTokenCounter,
        prompt_input_limit: int | None,
    ) -> MemoryRendering:
        instruction = _strip_env_boilerplate(current_instruction)
        decision = self._decision_for_instruction(instruction)
        if decision == "easy":
            text = "No prior tasks."
            tokens = prompt_token_counter(text)
            return MemoryRendering(
                text=text,
                requested_records=0,
                retained_records=0,
                dropped_records=0,
                truncated_records=0,
                prompt_input_tokens=tokens,
                prompt_input_limit=prompt_input_limit,
                metadata=self._metadata(
                    decision=decision,
                    rag_metadata=None,
                    used_rag=False,
                ),
            )

        rendering = self._rag.fit_for_prompt(
            current_instruction=current_instruction,
            prompt_token_counter=prompt_token_counter,
            prompt_input_limit=prompt_input_limit,
        )
        rendering.metadata = self._metadata(
            decision=decision,
            rag_metadata=rendering.metadata,
            used_rag=True,
        )
        return rendering

    def _decision_for_instruction(self, instruction: str) -> str:
        if instruction == self._active_instruction and self._active_decision:
            self._last_gate_metadata = {
                **self._last_gate_metadata,
                "cache_hit": True,
            }
            return self._active_decision

        self._active_instruction = instruction
        self._active_decision = None
        self._last_gate_metadata = {"cache_hit": False}

        attempts = self.gate_retries + 1
        gate_budget = self.gate_max_tokens
        decision = None
        raw = None
        last_exc: Exception | None = None
        for attempt_index in range(attempts):
            try:
                raw = self._call_gate(instruction, max_tokens=gate_budget)
                decision = _parse_gate_decision(raw)
                if decision is None:
                    raise RuntimeError(f"Gate returned unparsable content: {raw!r}")
                self._last_gate_metadata.update({
                    "raw_decision": raw,
                    "decision_source": "model",
                    "attempts": attempt_index + 1,
                    "gate_max_tokens": gate_budget,
                })
                break
            except Exception as exc:
                last_exc = exc
                gate_budget *= 2

        if decision is None:
            assert last_exc is not None
            if self.strict:
                raise RuntimeError(
                    f"Difficulty gate failed for instruction {instruction!r}: {last_exc}"
                ) from last_exc
            _LOGGER.warning(
                "DifficultyGatedRAGMemory: gate failed (%s); using %s.",
                last_exc,
                self.default_decision,
            )
            decision = self.default_decision
            self._last_gate_metadata.update({
                "raw_decision": None,
                "decision_source": "default",
                "attempts": attempts,
                "gate_max_tokens": gate_budget // 2,
                "gate_error": f"{type(last_exc).__name__}: {last_exc}",
            })

        self._active_decision = decision
        return decision

    def _call_gate(self, instruction: str, *, max_tokens: int | None = None) -> str:
        client = getattr(self.chat, "client", None)
        if client is None:
            raise RuntimeError("Chat model has no .client attribute.")
        resp = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": _GATE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Task instruction:\n{instruction}"},
            ],
            temperature=self.gate_temperature,
            max_tokens=max_tokens if max_tokens is not None else self.gate_max_tokens,
        )
        usage = _token_usage_from_response(resp, self.chat)
        if usage:
            _add_usage_to_active_tracker(usage)
            self._last_gate_metadata.update({
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
                "cost": usage["cost"],
                "n_api_calls": usage["n_api_calls"],
            })
        message = resp.choices[0].message
        content = getattr(message, "content", None) or ""
        if content.strip():
            return content

        # Do not retry: thinking models may have already generated useful text
        # in provider-specific reasoning fields, and another call just adds cost.
        reasoning_parts = []
        for attr in ("reasoning", "reasoning_content"):
            value = getattr(message, attr, None)
            if isinstance(value, str) and value.strip():
                reasoning_parts.append(value)
        extra = getattr(message, "model_extra", None)
        if isinstance(extra, dict):
            for attr in ("reasoning", "reasoning_content"):
                value = extra.get(attr)
                if isinstance(value, str) and value.strip():
                    reasoning_parts.append(value)

        reasoning = "\n".join(reasoning_parts)
        decision = _parse_gate_decision_from_reasoning(reasoning)
        if decision:
            return "B" if decision == "hard" else "A"
        return reasoning or ""

    def _metadata(
        self,
        *,
        decision: str,
        rag_metadata: dict | None,
        used_rag: bool,
    ) -> dict:
        return {
            "gate_decision": decision,
            "gate_used_rag": used_rag,
            "gate_model": self.model_name,
            "gate": dict(self._last_gate_metadata),
            "rag": rag_metadata or {
                "top_k": self.top_k,
                "n_indexed": len(getattr(self._rag, "_entries", [])),
            },
        }
