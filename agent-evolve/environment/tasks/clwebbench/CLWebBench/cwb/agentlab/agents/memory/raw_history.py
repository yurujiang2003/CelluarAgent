"""Raw trajectory memory — verbatim sliding-k / iso / full history.

This is the baseline our paper compares against: prior tasks are
concatenated into the prompt verbatim, with a sliding window of k
most-recent tasks (or all / none for `full` / `iso`). Token-budget
fitting drops oldest tasks first, then truncates oldest steps.

Equivalent to "trajectory replay" / "rolling-window memory" in the
literature (AgentBench, MemGPT 2023). Not a novel contribution —
this is the canonical memory baseline.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

from .base import MemoryRendering, MemoryStrategy, PromptTokenCounter

_LOGGER = logging.getLogger(__name__)


@dataclass
class RawHistoryMemory:
    """Verbatim trajectory memory with optional sliding window."""

    history_policy: str = "k"   # one of: iso, k, full
    history_k: int | None = 10  # window size for "k" policy
    name: str = "raw_history"

    def __post_init__(self) -> None:
        self.task_history: list = []
        if self.history_policy not in ("iso", "k", "full"):
            raise ValueError(
                f"history_policy={self.history_policy!r} not in {{'iso','k','full'}}"
            )
        # raw_history has nothing per-task to persist beyond the trajectory
        # itself (which is already in step_logs). Kept for protocol parity.
        self.last_update_metadata: dict | None = None

    # --- MemoryStrategy ---

    def update(self, record) -> None:
        self.task_history.append(record)

    def fit_for_prompt(
        self,
        *,
        current_instruction: str,
        prompt_token_counter: PromptTokenCounter,
        prompt_input_limit: int | None,
    ) -> MemoryRendering:
        # Local import to avoid a circular dependency: iccl_agent imports
        # from this module to construct the strategy, and we only need the
        # rendering helpers at call time.
        from cwb.agentlab.agents.iccl_agent import render_history_context

        retained = copy.deepcopy(self._select())
        requested = len(retained)
        dropped = 0
        truncated = 0

        def _render_count(records):
            text = render_history_context(records)
            return text, prompt_token_counter(text)

        text, tokens = _render_count(retained)

        # Drop oldest whole tasks until we fit
        while (
            prompt_input_limit is not None
            and retained
            and tokens > prompt_input_limit
            and len(retained) > 1
        ):
            retained = retained[1:]
            dropped += 1
            text, tokens = _render_count(retained)

        # Then truncate oldest steps within the still-too-fat first record
        if (
            prompt_input_limit is not None
            and retained
            and tokens > prompt_input_limit
        ):
            first = retained[0]
            while first.steps and tokens > prompt_input_limit:
                first.steps = first.steps[1:]
                truncated += 1
                text, tokens = _render_count(retained)
            if tokens > prompt_input_limit:
                retained = []
                dropped += 1
                text, tokens = _render_count(retained)

        return MemoryRendering(
            text=text,
            requested_records=requested,
            retained_records=len(retained),
            dropped_records=dropped,
            truncated_records=truncated,
            prompt_input_tokens=tokens,
            prompt_input_limit=prompt_input_limit,
            metadata={
                "history_policy": self.history_policy,
                "history_k": self.history_k,
            },
        )

    # --- internals ---

    def _select(self):
        if self.history_policy == "iso":
            if self.history_k is not None and self.history_k > 0:
                _LOGGER.warning(
                    "history_policy='iso' but history_k=%d supplied; ignoring k.",
                    self.history_k,
                )
            return []
        if self.history_policy == "full":
            return list(self.task_history)
        # "k"
        if self.history_k is None or self.history_k <= 0:
            return []
        return list(self.task_history[-self.history_k:])
