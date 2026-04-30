"""Pluggable memory strategies for the CWB ICCL agent.

The agent loop is unchanged across strategies. Each `MemoryStrategy` is
responsible for:
    * `update(record)` — called after a task completes; updates internal state
    * `fit_for_prompt(...)` — called per-step; returns the history_text that
      gets injected into the user prompt, plus bookkeeping metadata

Available strategies:
    * `RawHistoryMemory`    — verbatim trajectory memory (sliding-k / iso / full).
                              This is the original CL-WebBench behaviour.
    * `RollingSummaryMemory` — MemGPT-lite: per-task LLM-generated short
                              summary, FIFO buffer of N. References:
                              MemGPT (Packer et al. 2023, arXiv 2310.08560).
    * `RAGMemory`           — AWM-style top-k retrieval over instruction
                              embeddings. References: Agent Workflow Memory
                              (Wang et al. 2024, arXiv 2409.07429).
"""

from .base import MemoryRendering, MemoryStrategy
from .raw_history import RawHistoryMemory
from .rolling_summary import RollingSummaryMemory
from .rag import RAGMemory

__all__ = [
    "MemoryRendering",
    "MemoryStrategy",
    "RawHistoryMemory",
    "RollingSummaryMemory",
    "RAGMemory",
]
