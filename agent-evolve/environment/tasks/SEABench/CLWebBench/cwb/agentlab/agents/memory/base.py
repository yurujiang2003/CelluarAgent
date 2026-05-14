"""Memory-strategy interface used by the CWB ICCL agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

# Local import is forward-resolved; the actual TaskTranscriptRecord lives in
# iccl_agent.py. Putting the type here as `Any` keeps the import graph simple
# (memory/ does not need to know about agent internals beyond record shape).
TaskTranscriptRecord = Any


@dataclass
class MemoryRendering:
    """What a strategy returns to the agent each step.

    `text` is the history block injected into the user prompt at the
    "# Context" position. `metadata` is opaque per-strategy bookkeeping
    that gets logged into agent_stats / extra_info for downstream analysis.
    """

    text: str
    requested_records: int
    retained_records: int
    dropped_records: int
    truncated_records: int
    prompt_input_tokens: int
    prompt_input_limit: int | None
    metadata: dict = field(default_factory=dict)


# A function that takes a candidate `history_text` and returns the FULL
# prompt's input-token count (system + user combined). Strategies use this
# to do their own token-budget fitting if they need to (only RawHistoryMemory
# typically does — summary / RAG outputs are small enough by construction).
PromptTokenCounter = Callable[[str], int]


class MemoryStrategy(Protocol):
    """Interface every memory backend must implement."""

    name: str

    def update(self, record: TaskTranscriptRecord) -> None:
        """Called once after each task is fully completed.

        The strategy may store the record verbatim (raw history),
        condense it via an LLM call (rolling summary), or index it
        for later retrieval (RAG). Must not raise on malformed records.
        """
        ...

    def fit_for_prompt(
        self,
        *,
        current_instruction: str,
        prompt_token_counter: PromptTokenCounter,
        prompt_input_limit: int | None,
    ) -> MemoryRendering:
        """Render the memory context for the current task.

        `prompt_token_counter(history_text)` is provided by the agent so the
        strategy can iteratively shrink (or skip) records if the resulting
        full prompt would exceed `prompt_input_limit`. Strategies whose
        output is bounded by construction (summary / RAG) may ignore the
        counter and return their canonical rendering directly — but they
        must still report `prompt_input_tokens` for observability.
        """
        ...
