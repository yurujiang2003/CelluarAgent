"""Embedding-based retrieval-augmented agent for CL-WebBench.

This agent stores short task-level memory notes, embeds them with a sentence
embedding model, retrieves the most relevant notes for the current task via
cosine similarity, and injects only those notes into the prompt.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import bgym
import numpy as np
from browsergym.experiments.agent import Agent, AgentInfo
from sentence_transformers import SentenceTransformer

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.agents.iccl_agent import (
    _action_protocol_label,
    _call_with_tool_use,
    _model_uses_tool_calling,
    build_system_prompt,
    compact_contextual_observation,
    parse_react_action_response,
)
from cwb.agentlab.agents.minimal_agent import (
    DEFAULT_ACTION_SET_ARGS,
    DEFAULT_MODEL_KEY,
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
    retry,
)
from agentlab.llm.tracking import cost_tracker_decorator


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "please",
    "so",
    "that",
    "the",
    "their",
    "then",
    "this",
    "to",
    "up",
    "use",
    "with",
}
DEFAULT_RETRIEVAL_K = 3
DEFAULT_SUMMARY_MAX_STEPS = 4
DEFAULT_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class MemoryNote:
    instruction: str
    summary: str
    success: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)

    @property
    def retrieval_text(self) -> str:
        return f"Instruction: {self.instruction}\n{self.summary}"


@dataclass
class RetrievalHit:
    note: MemoryNote
    score: float
    cosine_similarity: float
    matched_terms: list[str]


@dataclass
class TaskTraceStep:
    step: int
    url: str
    title: str
    reasoning: str
    action: str
    last_action: str = ""
    last_action_error: str = ""


def _normalize_tokens(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall((text or "").lower())
        if token not in _STOPWORDS and len(token) > 1
    ]


def _overlap_terms(query: str, text: str) -> list[str]:
    return sorted(set(_normalize_tokens(query)) & set(_normalize_tokens(text)))


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm <= 0:
        return vector
    return vector / norm


def build_task_summary(
    instruction: str,
    steps: list[Any],
    *,
    success: bool,
    max_steps: int = DEFAULT_SUMMARY_MAX_STEPS,
) -> str:
    lines = [f"Task: {instruction or 'None'}", "Useful facts:"]
    facts: list[str] = []

    for step in steps[:max_steps]:
        title = (getattr(step, "title", "") or "").strip()
        url = (getattr(step, "url", "") or "").strip()
        action = (getattr(step, "action", "") or "").strip()
        error = (getattr(step, "last_action_error", "") or "").strip()

        if title:
            facts.append(f"Visited page: {title}.")
        elif url:
            facts.append(f"Visited URL: {url}.")
        if action:
            facts.append(f"Action tried: {action}.")
        if error:
            facts.append(f"Observed error: {error}.")

    if not facts:
        facts.append("No notable navigation details were recorded.")

    seen: set[str] = set()
    unique_facts: list[str] = []
    for fact in facts:
        if fact not in seen:
            unique_facts.append(fact)
            seen.add(fact)

    for fact in unique_facts[:5]:
        lines.append(f"- {fact}")

    lines.append("Outcome:")
    lines.append(f"- {'success' if success else 'not_success'}")
    if steps:
        path = " -> ".join(
            (getattr(step, "title", "") or getattr(step, "url", "") or "unknown")
            for step in steps[:max_steps]
        )
        lines.append(f"- key path: {path}")
    return "\n".join(lines)


class EmbeddingMemoryIndex:
    """Minimal in-memory vector index for task-level memory notes."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_text(self, text: str) -> np.ndarray:
        vector = self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vector, dtype=np.float32)

    def build_note(self, *, instruction: str, summary: str, success: bool, metadata: dict[str, Any]) -> MemoryNote:
        retrieval_text = f"Instruction: {instruction}\n{summary}"
        embedding = self.encode_text(retrieval_text)
        return MemoryNote(
            instruction=instruction,
            summary=summary,
            success=success,
            metadata=dict(metadata),
            embedding=embedding.tolist(),
        )

    def retrieve(
        self,
        query: str,
        notes: list[MemoryNote],
        *,
        k: int = DEFAULT_RETRIEVAL_K,
    ) -> list[RetrievalHit]:
        if not notes or k <= 0:
            return []

        query_vector = _l2_normalize(self.encode_text(query))
        hits: list[RetrievalHit] = []
        for note in notes:
            if not note.embedding:
                continue
            note_vector = _l2_normalize(np.asarray(note.embedding, dtype=np.float32))
            cosine_similarity = float(np.dot(query_vector, note_vector))
            score = cosine_similarity + (0.02 if note.success else 0.0)
            hits.append(
                RetrievalHit(
                    note=note,
                    score=score,
                    cosine_similarity=cosine_similarity,
                    matched_terms=_overlap_terms(query, note.retrieval_text),
                )
            )

        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]


def render_retrieved_memory(hits: list[RetrievalHit]) -> str:
    if not hits:
        return "No relevant previous notes."

    blocks: list[str] = []
    for index, hit in enumerate(hits, start=1):
        lines = [
            f"## Memory Note [{index}]",
            f"Instruction: {hit.note.instruction or 'None'}",
            f"Cosine similarity: {hit.cosine_similarity:.4f}",
            f"Matched terms: {', '.join(hit.matched_terms) or 'None'}",
            hit.note.summary,
        ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_rag_prompt(
    obs: dict,
    current_trace: list[Any],
    retrieved_memory_text: str,
) -> str:
    error_text = obs.get("last_action_error") or "None"
    if current_trace:
        trace_text = "\n\n".join(
            (
                f"Step {step.step}: URL={step.url} | Title={step.title} | "
                f"last_action={step.last_action or 'None'} | "
                f"error={step.last_action_error or 'None'}\n"
                f"<think>\n{step.reasoning}\n</think>\n"
                f"<action>\n{step.action}\n</action>"
            )
            for step in current_trace
        )
    else:
        trace_text = "No previous steps in this task."

    return f"""# Retrieved Memory
{retrieved_memory_text}

# Current Task Instruction
{obs.get("goal_text", "")}

# Current Task State
Current page:
- URL: {obs.get("url", "")}
- Title: {obs.get("title", "")}

Last environment feedback:
- last_action: {obs.get("last_action", "") or "None"}
- last_action_error: {error_text}

Current task trajectory:
{trace_text}

Current AXTree:
{obs.get("axtree_txt", "")}

Current pruned HTML:
{obs.get("pruned_html", "")}
"""


@dataclass
class CWBRAGAgentArgs(AgentArgs):
    agent_name: str | None = None
    model_key: str = DEFAULT_MODEL_KEY
    chat_model_args: BaseModelArgs | None = None
    max_retry: int = 3
    action_set_args: bgym.HighLevelActionSetArgs | None = None
    retrieval_k: int = DEFAULT_RETRIEVAL_K
    summary_max_steps: int = DEFAULT_SUMMARY_MAX_STEPS
    current_task_trace_window: int = 6
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME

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
        return CWBRAGAgent(
            chat_model_args=copy.deepcopy(self.chat_model_args),
            action_set_args=copy.deepcopy(self.action_set_args),
            max_retry=self.max_retry,
            retrieval_k=self.retrieval_k,
            summary_max_steps=self.summary_max_steps,
            current_task_trace_window=self.current_task_trace_window,
            embedding_model_name=self.embedding_model_name,
        )


class CWBRAGAgent(Agent):
    def __init__(
        self,
        *,
        chat_model_args: BaseModelArgs,
        action_set_args: bgym.HighLevelActionSetArgs,
        max_retry: int,
        retrieval_k: int,
        summary_max_steps: int,
        current_task_trace_window: int,
        embedding_model_name: str,
    ):
        self.chat = chat_model_args.make_model()
        self.chat_model_args = chat_model_args
        self.action_set_args = copy.deepcopy(action_set_args)
        self.action_set = self.action_set_args.make_action_set()
        self.max_retry = max_retry
        self.retrieval_k = max(0, retrieval_k)
        self.summary_max_steps = max(1, summary_max_steps)
        self.current_task_trace_window = max(1, current_task_trace_window)
        self.embedding_model_name = embedding_model_name
        self._use_tool_calling = _model_uses_tool_calling(chat_model_args.model_name)
        self.memory_index = EmbeddingMemoryIndex(model_name=embedding_model_name)
        self.memory_notes: list[MemoryNote] = []
        self.current_instruction = ""
        self.step_records: list[TaskTraceStep] = []
        self.last_retrieval_hits: list[RetrievalHit] = []
        self.last_task_success = False
        self.reset(seed=None)

    def reset(self, seed=None):
        self.seed = seed
        self.current_instruction = ""
        self.step_records = []
        self.last_retrieval_hits = []
        self.last_task_success = False

    def obs_preprocessor(self, obs: dict) -> dict:
        processed = super().obs_preprocessor(obs)
        return compact_contextual_observation(
            raw_obs=obs,
            processed_obs=processed,
            history_axtree_max_lines=80,
        )

    def start_task(self, instruction: str) -> None:
        self.current_instruction = instruction
        self.step_records = []
        self.last_task_success = False
        self.last_retrieval_hits = self.memory_index.retrieve(
            instruction,
            self.memory_notes,
            k=self.retrieval_k,
        )

    def set_last_task_outcome(self, *, success: bool) -> None:
        self.last_task_success = bool(success)

    @cost_tracker_decorator
    def get_action(self, obs: Any) -> tuple[str, dict]:
        action_description = self.action_set.describe(with_long_description=False)
        system_prompt_text = build_system_prompt(action_description)
        current_trace = self.step_records[-self.current_task_trace_window :]
        retrieved_memory_text = render_retrieved_memory(self.last_retrieval_hits)

        system_prompt = SystemMessage(system_prompt_text)
        human_prompt = HumanMessage(
            build_rag_prompt(
                obs=obs,
                current_trace=current_trace,
                retrieved_memory_text=retrieved_memory_text,
            )
        )
        chat_messages = Discussion([system_prompt, human_prompt])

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
                tool_usage = {}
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
            tool_usage = {}
            action = 'report_infeasible("Agent response could not be parsed.")'
            think = str(exc)
            busted_retry = 1
            n_retry = self.max_retry

        self.step_records.append(
            TaskTraceStep(
                step=len(self.step_records) + 1,
                url=obs.get("url", ""),
                title=obs.get("title", ""),
                reasoning=think,
                action=action,
                last_action=obs.get("last_action", ""),
                last_action_error=obs.get("last_action_error", ""),
            )
        )

        stats = self.chat.get_stats()
        stats.update(tool_usage)
        stats.update(
            {
                "n_retry": n_retry,
                "busted_retry": busted_retry,
                "prompt_length": len(chat_messages),
                "response_length": len(think or ""),
                "action_protocol": _action_protocol_label(self._use_tool_calling),
                "memory_notes_total": len(self.memory_notes),
                "retrieval_k": self.retrieval_k,
                "retrieved_note_count": len(self.last_retrieval_hits),
                "embedding_model_name": self.embedding_model_name,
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
                    "retrieval_hits": [asdict(hit) for hit in self.last_retrieval_hits],
                },
            ),
        )

    def complete_task(self) -> MemoryNote:
        summary = build_task_summary(
            self.current_instruction,
            self.step_records,
            success=self.last_task_success,
            max_steps=self.summary_max_steps,
        )
        note = self.memory_index.build_note(
            instruction=self.current_instruction,
            summary=summary,
            success=self.last_task_success,
            metadata={"n_steps": len(self.step_records)},
        )
        self.memory_notes.append(note)
        return note
