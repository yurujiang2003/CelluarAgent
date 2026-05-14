"""RAG memory over instruction embeddings (AWM-style).

Each completed task's instruction is embedded with a sentence-transformer.
At query time, the current instruction is embedded and the top-k most
similar past tasks are retrieved and injected into the prompt as a
"Relevant Past Tasks" block, including their action sequences (the
agent-readable workflow).

Reference:
    Agent Workflow Memory (Wang, Mao, Fried, Neubig, 2024)
    arXiv:2409.07429
    https://github.com/zorazrw/agent-workflow-memory

Departures from AWM proper:
    * No workflow induction — we retrieve raw (instruction, action-seq)
      tuples directly. AWM additionally distills these into reusable
      "workflows" via an LLM step. We omit that to keep the baseline
      simple, single-shot, and not dependent on a second LLM pass.
    * No success filtering — all completed tasks are eligible for
      retrieval (success flag is reported in the rendering so the
      agent can weigh it).

Embedding backend defaults to `sentence-transformers` with
`BAAI/bge-small-en-v1.5` (33M params, 384-d, runs on CPU). If the
package is unavailable, the strategy falls back to a deterministic
hash-based embedding with a clear warning — useful for smoke tests
but NOT for serious comparisons.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from .base import MemoryRendering, MemoryStrategy, PromptTokenCounter

_LOGGER = logging.getLogger(__name__)


# ----- embedding backends ----------------------------------------------------

class _SentenceTransformerEmbedder:
    """Wraps sentence-transformers; loads model lazily."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        # Import at construction time so ImportError surfaces here, not on
        # first `embed()` — the fallback path in `_make_embedder` relies on
        # this to swap to the hash embedder when the package is missing.
        from sentence_transformers import SentenceTransformer  # noqa: F401
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def embed(self, text: str) -> list[float]:
        self._ensure_loaded()
        # bge-* models recommend l2-normalized outputs for cosine retrieval
        v = self._model.encode(text, normalize_embeddings=True)
        return v.tolist()


class _HashEmbedder:
    """Fallback when sentence-transformers is missing.

    Deterministic, reproducible, model-free — but not semantically
    meaningful. Use only for smoke tests; switch to a real embedder
    before reporting numbers.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        # Each dim is the normalized count of a hashed token bucket.
        v = [0.0] * self.dim
        for tok in (text or "").lower().split():
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


def _make_embedder(model_name: str | None, *, strict: bool = True) -> Any:
    """Build the embedder. With strict=True (default), missing
    sentence-transformers raises immediately rather than silently
    degrading to the hash backend — silent degradation in a baseline
    invalidates the comparison."""
    if not model_name:
        model_name = "BAAI/bge-small-en-v1.5"
    try:
        return _SentenceTransformerEmbedder(model_name)
    except ImportError as exc:
        if strict:
            raise RuntimeError(
                "sentence-transformers is required for RAGMemory in strict "
                "mode but is not installed. Install with "
                "`pip install sentence-transformers` before running "
                "reportable experiments. Pass strict=False to opt into the "
                "hash-based fallback embedder (smoke tests only)."
            ) from exc
        _LOGGER.warning(
            "sentence-transformers not installed; RAGMemory falling back to "
            "hash-based embedder. THIS IS NOT A REAL RAG BASELINE — only "
            "appropriate for smoke tests. The fallback is recorded in "
            "metadata as `actual_embedder_backend=hash`."
        )
        return _HashEmbedder()


def _strip_env_boilerplate(instruction: str) -> str:
    """Remove env-specific intro that's prepended uniformly to every task in
    that env (e.g. CorpDesk's "You are logged in to CorpDesk..." preamble
    added by `cwb/browsergym/task.py:_instruction_text`). The boilerplate
    is essentially a per-env system prompt — leaving it in dominates
    cosine similarity in RAG since every past task shares the same prefix.

    Convention used by CWB: the env-specific preamble (when present) ends
    with a "\n\nTask: " separator before the actual task description.
    Shopping tasks have no preamble; they pass through unchanged.
    """
    if not instruction:
        return ""
    marker = "\n\nTask: "
    idx = instruction.find(marker)
    if idx >= 0:
        return instruction[idx + len(marker):].strip()
    return instruction.strip()


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ----- rendering -------------------------------------------------------------

def _format_action_sequence(steps: list, max_steps: int = 20) -> str:
    if not steps:
        return "(no actions recorded)"
    rendered = []
    for i, s in enumerate(steps[:max_steps], start=1):
        action = (getattr(s, "action", "") or "").strip() or "(no-op)"
        rendered.append(f"  {i}. {action}")
    if len(steps) > max_steps:
        rendered.append(f"  ... ({len(steps) - max_steps} more steps elided)")
    return "\n".join(rendered)


def _success_marker(record) -> str:
    """Best-effort success/failure indicator from the last step's error."""
    steps = getattr(record, "steps", None) or []
    if not steps:
        return "unknown"
    last = steps[-1]
    if (getattr(last, "last_action_error", "") or "").strip():
        return "ended with error"
    if "submit(" in (getattr(last, "action", "") or ""):
        return "submitted (likely success)"
    return "unknown"


def _render_retrieved(entries: list[dict]) -> str:
    if not entries:
        return "No relevant past tasks."
    lines = ["## Relevant Past Tasks (top-k by instruction similarity)", ""]
    for rank, entry in enumerate(entries, start=1):
        rec = entry["record"]
        sim = entry["similarity"]
        # Strip the env preamble from the rendered instruction too — the
        # agent already has it in the current task's prompt; reprinting it
        # per retrieved task wastes tokens and adds nothing.
        instr = _strip_env_boilerplate((rec.instruction or "").strip()) or "None"
        lines.append(f"### Relevant Task [{rank}] (cosine = {sim:.3f})")
        lines.append(f"Instruction: {instr}")
        lines.append(f"Outcome: {_success_marker(rec)}")
        lines.append("Action sequence:")
        lines.append(_format_action_sequence(rec.steps or []))
        lines.append("")
    lines.append("---")
    return "\n".join(lines)


# ----- strategy --------------------------------------------------------------

@dataclass
class RAGMemory:
    """Top-k retrieval over instruction embeddings."""

    embedding_model: str | None = "BAAI/bge-small-en-v1.5"
    top_k: int = 3
    strict: bool = True   # raise if requested embedder unavailable
    name: str = "rag"

    def __post_init__(self) -> None:
        # Each entry: {"record": TaskTranscriptRecord, "embedding": list[float]}
        self._entries: list[dict] = []
        self._embedder = _make_embedder(self.embedding_model, strict=self.strict)
        self._actual_backend = type(self._embedder).__name__
        # Persist-on-disk hook: runner reads this after each `update()`.
        self.last_update_metadata: dict | None = None

    # --- MemoryStrategy ---

    def update(self, record) -> None:
        full_instruction = (getattr(record, "instruction", "") or "").strip()
        instruction = _strip_env_boilerplate(full_instruction)
        if not instruction:
            _LOGGER.debug("RAGMemory: empty instruction; skipping index.")
            self.last_update_metadata = {
                "indexed": False,
                "reason": "empty_instruction",
                "n_indexed_after": len(self._entries),
            }
            return
        try:
            emb = self._embedder.embed(instruction)
        except Exception as exc:
            _LOGGER.warning("RAGMemory: embed failed (%s); skipping.", exc)
            self.last_update_metadata = {
                "indexed": False,
                "reason": f"embed_failed:{type(exc).__name__}",
                "n_indexed_after": len(self._entries),
            }
            return
        self._entries.append({"record": record, "embedding": emb})
        self.last_update_metadata = {
            "indexed": True,
            "instruction": instruction,
            "embedding_norm": float(sum(x * x for x in emb) ** 0.5),
            "n_indexed_after": len(self._entries),
            "actual_embedder_backend": self._actual_backend,
        }

    def fit_for_prompt(
        self,
        *,
        current_instruction: str,
        prompt_token_counter: PromptTokenCounter,
        prompt_input_limit: int | None,
    ) -> MemoryRendering:
        retrieved = self._retrieve(current_instruction, self.top_k)
        text = _render_retrieved(retrieved)
        tokens = prompt_token_counter(text)
        retained = list(retrieved)
        dropped = 0

        # Token-budget fitting: drop the lowest-similarity retrieved task
        # one at a time until we fit. Retrieved blocks are bounded but
        # individual tasks with long action sequences can still bloat.
        while (
            prompt_input_limit is not None
            and retained
            and tokens > prompt_input_limit
        ):
            retained = retained[:-1]
            dropped += 1
            text = _render_retrieved(retained)
            tokens = prompt_token_counter(text)

        return MemoryRendering(
            text=text,
            requested_records=len(retrieved),
            retained_records=len(retained),
            dropped_records=dropped,
            truncated_records=0,
            prompt_input_tokens=tokens,
            prompt_input_limit=prompt_input_limit,
            metadata={
                "embedding_model_requested": self.embedding_model or "(default)",
                "actual_embedder_backend": self._actual_backend,
                "is_hash_fallback": self._actual_backend == "_HashEmbedder",
                "top_k": self.top_k,
                "n_indexed": len(self._entries),
                # Per-step retrieval log: which past tasks did this step pull?
                # We strip the env preamble (which RAG also strips before
                # embedding) so what's logged is the same discriminative
                # text that drove the cosine score — easier to audit and
                # to map back to a task_id post-hoc.
                "retrieved": [
                    {
                        "instruction": _strip_env_boilerplate(
                            getattr(e["record"], "instruction", "") or ""
                        ),
                        "similarity": round(e["similarity"], 4),
                    }
                    for e in retrieved
                ],
                "strict": self.strict,
            },
        )

    # --- internals ---

    def _retrieve(self, query: str, k: int) -> list[dict]:
        # Strip env preamble from the query too — must mirror what was
        # done at indexing time (see `update`) for the cosine geometry to
        # be consistent.
        query = _strip_env_boilerplate(query)
        if not self._entries or not query:
            return []
        try:
            q_emb = self._embedder.embed(query)
        except Exception as exc:
            _LOGGER.warning("RAGMemory: query embed failed (%s); returning empty.", exc)
            return []
        scored = [
            {"record": e["record"], "similarity": _cosine(q_emb, e["embedding"])}
            for e in self._entries
        ]
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[: max(0, k)]
