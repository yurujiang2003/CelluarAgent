"""Atom-overlap-controlled history injection (intervention experiment).

For each task, instead of using the verbatim sliding-k window of *prior*
tasks in the run order, we **inject** k trajectories selected from a
fixed offline corpus of ISO baseline runs, ranked by atom overlap with
the current task's atom set.

Two complementary selection modes:

    "max_overlap" — take the k corpus tasks with the LARGEST
                    |atoms(current) ∩ atoms(corpus_task)|. High
                    coverage AND high relevance. Tests the upper
                    bound of ICCL benefit.

    "min_overlap" — take the k corpus tasks with the SMALLEST
                    overlap. Coverage ≈ 0, relevance ≈ 0; pure
                    pollution. Tests whether irrelevant context
                    actively hurts.

Together with the existing ``iso`` baseline (no history) and
``raw_history`` random-order sweep (mixed signal), these two cells
cleanly bracket the atom-overlap effect:

    max − iso  ≈  pure relevance/coverage gain
    iso − min  ≈  pure pollution loss

Atom-overlap definition mirrors ``coverage_within_task.py``:
exact ``(kind, key)`` match on transferable atoms in
``analysis/task_atoms.json``. The third tuple element is the atom flavor;
``entity_anchor`` atoms are ignored because they are not reusable knowledge.

The corpus is built once via ``scripts/build_intervention_corpus.py``
from a previous ISO sweep — same trajectories are reused across
all (selection × k) cells of the intervention sweep so the only thing
varying is which k corpus tasks get injected.
"""

from __future__ import annotations

import copy
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import MemoryRendering, PromptTokenCounter

_LOGGER = logging.getLogger(__name__)


_ENV_PREAMBLE_MARKER = "\n\nTask: "


def _strip_env_boilerplate(instruction: str) -> str:
    if not instruction:
        return ""
    idx = instruction.find(_ENV_PREAMBLE_MARKER)
    if idx >= 0:
        return instruction[idx + len(_ENV_PREAMBLE_MARKER):].strip()
    return instruction.strip()


def _atoms_set(atoms_list) -> set[tuple[str, str]]:
    """Extract transferable (kind, key) atoms from task_atoms.json."""
    return {
        (a[0], a[1])
        for a in (atoms_list or [])
        if isinstance(a, list) and len(a) >= 2 and (len(a) < 3 or a[2] == "semantic")
    }


def _record_from_corpus_entry(entry: dict):
    """Build a TaskTranscriptRecord from a corpus dict entry. Local import
    avoids a circular dependency with iccl_agent at module load time."""
    from cwb.agentlab.agents.iccl_agent import (
        TaskTranscriptRecord,
        TaskTranscriptStep,
    )
    steps = [
        TaskTranscriptStep(
            step=int(s.get("step") or (i + 1)),
            url=s.get("url") or "",
            title=s.get("title") or "",
            history_axtree_txt=s.get("history_axtree_txt") or "",
            reasoning=s.get("reasoning") or "",
            action=s.get("action") or "",
            last_action=s.get("last_action") or "",
            last_action_error=s.get("last_action_error") or "",
        )
        for i, s in enumerate(entry.get("steps") or [])
    ]
    return TaskTranscriptRecord(
        instruction=entry.get("instruction") or "",
        steps=steps,
    )


@dataclass
class InjectedOverlapMemory:
    """Inject k corpus trajectories ranked by atom overlap with the current task."""

    corpus_path: str
    selection: str = "max_overlap"   # max_overlap | min_overlap | random_overlap
    top_k: int = 15
    seed: int = 0                    # deterministic tie-break / shuffle
    name: str = "injected_overlap"

    def __post_init__(self) -> None:
        if self.selection not in {"max_overlap", "min_overlap", "random_overlap"}:
            raise ValueError(
                f"selection={self.selection!r} not in "
                "{'max_overlap', 'min_overlap', 'random_overlap'}"
            )
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")

        path = Path(self.corpus_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Intervention corpus not found at {path}. "
                "Build it first: `python scripts/build_intervention_corpus.py`."
            )
        with path.open(encoding="utf-8") as fh:
            corpus_raw: dict = json.load(fh)
        if not corpus_raw:
            raise RuntimeError(f"Intervention corpus is empty: {path}.")

        self._corpus: dict[str, dict] = corpus_raw
        # Pre-compute atom sets and a stripped-instruction → task_id index
        # for excluding the current task from selection.
        self._atom_sets: dict[str, set[tuple[str, str]]] = {
            tid: _atoms_set(entry.get("atoms"))
            for tid, entry in corpus_raw.items()
        }
        self._instr_to_tid: dict[str, str] = {
            (entry.get("instruction_stripped") or "").strip(): tid
            for tid, entry in corpus_raw.items()
            if entry.get("instruction_stripped")
        }
        # Per-env partition so we never inject cross-domain trajectories.
        self._env_pool: dict[str, list[str]] = {}
        for tid, entry in corpus_raw.items():
            env = entry.get("env") or ""
            self._env_pool.setdefault(env, []).append(tid)

        self._n_resolved = 0
        self._n_unresolved = 0

        # Strategy state hook (unused by this strategy — corpus is fixed).
        self.last_update_metadata: dict | None = None

        _LOGGER.info(
            "InjectedOverlapMemory loaded: %d corpus tasks, "
            "selection=%s, top_k=%d, envs=%s",
            len(self._corpus),
            self.selection,
            self.top_k,
            sorted(self._env_pool),
        )

    # --- MemoryStrategy ---

    def update(self, record) -> None:
        """No-op: corpus is fixed offline. Online task completions don't
        modify the injection pool — that would re-introduce ordering
        confounds the intervention is designed to remove."""
        self.last_update_metadata = {"corpus_size": len(self._corpus)}

    def fit_for_prompt(
        self,
        *,
        current_instruction: str,
        prompt_token_counter: PromptTokenCounter,
        prompt_input_limit: int | None,
    ) -> MemoryRendering:
        from cwb.agentlab.agents.iccl_agent import render_history_context

        current_tid, current_atoms, env = self._resolve_current(current_instruction)
        selected_tids, ranking_meta = self._select(current_tid, current_atoms, env)

        records = [_record_from_corpus_entry(self._corpus[t]) for t in selected_tids]
        retained = copy.deepcopy(records)
        requested = len(retained)
        dropped = 0
        truncated = 0

        def _render_count(recs):
            text = render_history_context(recs)
            return text, prompt_token_counter(text)

        text, tokens = _render_count(retained)

        # Same token-budget shrinking policy as RawHistoryMemory: drop
        # whole tasks first (here from the BACK of the list = lowest-rank
        # for max_overlap, highest-rank for min_overlap), then truncate
        # oldest steps inside the still-too-fat first record.
        while (
            prompt_input_limit is not None
            and retained
            and tokens > prompt_input_limit
            and len(retained) > 1
        ):
            retained = retained[:-1]
            dropped += 1
            text, tokens = _render_count(retained)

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
                "selection": self.selection,
                "top_k": self.top_k,
                "current_task_id": current_tid,
                "current_atoms_n": len(current_atoms),
                "env": env,
                "selected_task_ids": selected_tids,
                "ranking": ranking_meta,
                "corpus_size": len(self._corpus),
                "n_resolved_so_far": self._n_resolved,
                "n_unresolved_so_far": self._n_unresolved,
            },
        )

    # --- internals ---

    def _resolve_current(
        self,
        current_instruction: str,
    ) -> tuple[str | None, set[tuple[str, str]], str]:
        """Look up the current task in the corpus by stripped instruction.

        Returns (task_id_or_None, atom_set, env). When unresolved we
        fall back to the empty atom set + empty env pool so downstream
        selection naturally returns nothing — and we log a warning so the
        run is not silently mis-injecting.
        """
        stripped = _strip_env_boilerplate(current_instruction).strip()
        tid = self._instr_to_tid.get(stripped)
        if tid is None:
            self._n_unresolved += 1
            _LOGGER.warning(
                "InjectedOverlapMemory: current instruction did not match any "
                "corpus task. Falling back to empty injection. "
                "Stripped instruction (first 120 chars): %r",
                stripped[:120],
            )
            return None, set(), ""
        self._n_resolved += 1
        return tid, self._atom_sets.get(tid, set()), self._corpus[tid].get("env") or ""

    def _select(
        self,
        current_tid: str | None,
        current_atoms: set[tuple[str, str]],
        env: str,
    ) -> tuple[list[str], list[dict]]:
        """Rank corpus tasks by overlap with `current_atoms`, drop the
        current task itself, then take top-k according to ``self.selection``:
        max_overlap (top by descending overlap), min_overlap (top by
        ascending overlap), or random_overlap (seeded shuffle, no overlap
        ranking — control arm for the coverage-as-mediator hypothesis).
        Deterministic seeded shuffle BEFORE sorting ensures stable tie-break
        for max/min and reproducible random selection."""
        if self.top_k == 0 or not env:
            return [], []
        pool = [t for t in self._env_pool.get(env, []) if t != current_tid]
        if not pool:
            return [], []

        rng = random.Random(self.seed)
        shuffled = list(pool)
        rng.shuffle(shuffled)

        scored = []
        for t in shuffled:
            inter = current_atoms & self._atom_sets.get(t, set())
            scored.append({
                "task_id": t,
                "overlap": len(inter),
                "n_atoms_corpus": len(self._atom_sets.get(t, set())),
            })

        if self.selection == "random_overlap":
            # Skip overlap-based sorting; the seeded shuffle above provides
            # the random order. Take the first top_k.
            chosen = scored[: self.top_k]
        else:
            reverse = (self.selection == "max_overlap")
            scored.sort(key=lambda r: r["overlap"], reverse=reverse)
            chosen = scored[: self.top_k]

        return [r["task_id"] for r in chosen], chosen
