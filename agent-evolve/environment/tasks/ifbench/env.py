"""IFBench task environment adapter.

Single-turn instruction-following:
- Reset loads one prompt from a local IFBench JSONL split.
- The agent reads the prompt via ``env_observe`` and must produce a
  single response that satisfies every constraint named in
  ``instruction_id_list``.
- ``env_step(answer=…)`` runs IFBench's official strict + loose
  verifiers (vendored under ``ifbench_lib``) and returns the score.

There is **no network** beyond the optional first-time NLTK resource
download, which is pre-cached by ``scripts/prepare_ifbench_dataset.py``.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment
from .evaluator import evaluate_response

DEFAULT_DATASET = "allenai/IFBench_test"
DEFAULT_SPLIT = "test"

# Per-process cache of the most recent env_step verdict.
#
# Why: ``AgentLoop`` truncates every tool result to 500 chars in
# ``trace.tool_calls_log.result_preview`` (see ``agent/loop.py``), but a
# complete IFBench verdict carries the full prompt + full response +
# per-instruction arrays and routinely exceeds 1 KB. The truncated JSON
# is unparseable, so ``runtime._extract_last_step_result`` would
# ``json.loads`` → fail → return ``{}`` → ``extract_outcome`` returns
# 0.0, silently zeroing the reward signal even on passing episodes.
#
# Mirrors SWE-Bench's ``_LAST_SUBMISSIONS`` pattern: ``step()`` publishes
# the full verdict here; the runtime falls back to ``get_last_verdict()``
# when the trace preview is unrecoverable.
#
# Invariant: ``_LAST_VERDICT`` holds either the verdict of the most
# recent **completed** ``step()`` call in this process, or ``None``.
# ``step()`` clears it at entry so a mid-step exception cannot leak a
# stale previous-episode verdict into the current episode's outcome.
_LAST_VERDICT: dict[str, Any] | None = None

# Files on disk are produced by ``scripts/prepare_ifbench_dataset.py``.
# They follow the shared "<split>.jsonl" convention used by Omni-MATH /
# Terminal-Bench so the launcher scripts can autodiscover them.
_FILENAME_CANDIDATES = (
    "ifbench_{split}.jsonl",
    "{split}.jsonl",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_split_path(root: Path, split: str) -> Path:
    """Resolve the JSONL file for ``split`` under ``root``.

    Raises a clear ``FileNotFoundError`` listing all paths we tried so
    the user knows exactly which file to create / where to point
    ``IFBENCH_LOCAL_DATASET`` at. Falls back to the original
    ``IFBench_test.jsonl`` when ``split=='full'`` so the verifier can be
    run end-to-end without preparing splits first.
    """
    if root.is_file():
        return root

    candidates: list[Path] = [root / pat.format(split=split) for pat in _FILENAME_CANDIDATES]
    if split == "full":
        # Prep script writes ``ifbench_full.jsonl``; the vendored
        # upstream copy lives at ``ifbench_upstream.jsonl`` (the
        # filename was lowercased to avoid colliding with the generated
        # ``ifbench_test.jsonl`` split on case-insensitive file systems).
        candidates.append(root / "ifbench_full.jsonl")
        candidates.append(root / "ifbench_upstream.jsonl")

    for candidate in candidates:
        if candidate.exists():
            return candidate

    expected = ", ".join(c.name for c in candidates)
    raise FileNotFoundError(
        f"No IFBench dataset file found for split={split!r} under {root}. "
        f"Expected one of: {expected}. "
        f"Run: python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py"
    )


def _format_sample(row: dict[str, Any], idx: int) -> dict[str, Any]:
    """Normalize one upstream row to our internal schema.

    The upstream HF dataset shape is preserved verbatim (``prompt``,
    ``instruction_id_list``, ``kwargs``) — the verifier reads those
    fields directly. We only add a stable ``id`` (``key``) and a
    fallback ``idx_<n>`` for rows missing one.
    """
    raw_id = row.get("key") if row.get("key") not in (None, "") else f"idx_{idx}"
    return {
        "id": str(raw_id),
        "prompt": str(row.get("prompt", "")),
        "instruction_id_list": list(row.get("instruction_id_list", [])),
        "kwargs": [dict(kw) for kw in row.get("kwargs", [])],
        "metadata": {
            "key": str(raw_id),
            "num_instructions": len(row.get("instruction_id_list", [])),
        },
    }


@dataclass
class _IFBenchSession:
    split: str
    samples: list[dict[str, Any]]
    idx: int = 0
    last_result: dict[str, Any] | None = None

    @property
    def done(self) -> bool:
        return self.idx >= len(self.samples)

    def current(self) -> dict[str, Any]:
        if self.done:
            raise IndexError("No current IFBench sample. Call env_reset().")
        return self.samples[self.idx]


_ANSWER_FORMAT_HINT = (
    "Output ONLY the final answer text that satisfies every constraint "
    "stated in the prompt. Do NOT include any preamble, explanation, "
    "meta commentary, code fences, or markdown decoration around the "
    "answer — those characters will be counted by the verifier."
)


class IFBenchEnvironment(TaskEnvironment):
    """IFBench as a one-step instruction-following environment."""

    def __init__(self, dataset_root: Path | None = None):
        self.dataset_root = dataset_root or (Path(__file__).resolve().parent / "dataset")
        self._cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._session: _IFBenchSession | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_dataset(self, *, split: str, local_dataset: str | None) -> list[dict[str, Any]]:
        local_path = Path(local_dataset).expanduser() if local_dataset else self.dataset_root
        path = _resolve_split_path(local_path, split)
        key = (str(path), split)
        if key not in self._cache:
            self._cache[key] = _load_jsonl(path)
        return self._cache[key]

    # ------------------------------------------------------------------
    # TaskEnvironment API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        split: str = DEFAULT_SPLIT,
        seed: int | None = None,
        shuffle: bool = False,
        limit: int | None = None,
        dataset: str = DEFAULT_DATASET,
        local_dataset: str | None = None,
    ) -> dict[str, Any]:
        """Initialize a session over the requested split.

        Three iteration modes, all deterministic and all in a single
        consistent ``(seed, shuffle, limit)`` contract so every caller
        — main.py's auto_run, the five baselines, and direct ad-hoc
        scripts — selects samples the same way:

        1. ``shuffle=True``  → shuffle with ``seed`` then take ``limit``.
           Same sample iff same seed.
        2. ``shuffle=False, seed is not None`` → use ``seed`` as a
           **deterministic rotation offset**. ``seed=N, limit=1`` picks
           ``samples[N % len]`` (wraps when ``N >= len``). This is the
           contract the runtime handler relies on: ``ep_index_1_based``
           maps to ``seed = base + ep - 1``, so ep 1 → row 0, ep 2 →
           row 1, … which aligns with
           ``IFBenchAdapter.task_key_for_episode`` (``keys[ep-1]``).
           Before this, ``shuffle=False`` ignored ``seed`` and
           ``limit=1`` always returned row 0, silently training every
           episode on the same prompt.
        3. ``shuffle=False, seed is None``  → legacy sequential slice
           ``samples[:limit]``. Used by ad-hoc tests that don't care
           about which sample they get. Preserved for backwards
           compatibility.
        """
        rows = self._load_dataset(split=split, local_dataset=local_dataset)
        samples = [_format_sample(row, idx=i) for i, row in enumerate(rows)]
        if not samples:
            raise RuntimeError(f"No IFBench samples loaded for split={split!r}.")
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(samples)
        elif seed is not None:
            # Rotate so index ``seed`` becomes the first element. With
            # ``limit=1`` this picks ``samples[seed % len]``; with larger
            # limits it continues sequentially and wraps, which keeps
            # any multi-sample session deterministic on the seed.
            offset = int(seed) % len(samples)
            samples = samples[offset:] + samples[:offset]
        if limit is not None:
            samples = samples[: max(0, int(limit))]
        if not samples:
            raise RuntimeError(f"No IFBench samples after limit={limit!r}.")
        self._session = _IFBenchSession(split=split, samples=samples, idx=0)
        return self.observe()

    def observe(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        sample = self._session.current()
        return {
            "task": "ifbench",
            "split": self._session.split,
            "sample_index": self._session.idx,
            "id": sample["id"],
            "prompt": sample["prompt"],
            "instruction_count": len(sample["instruction_id_list"]),
            "instruction_id_list": list(sample["instruction_id_list"]),
            "answer_format": _ANSWER_FORMAT_HINT,
            "metadata": dict(sample["metadata"]),
        }

    def step(self, *, answer: str) -> dict[str, Any]:
        """Score an answer with IFBench's strict + loose verifiers.

        Returns the same flat dict for every call (idempotent on
        repeats — the second call returns the cached last result so an
        agent that calls ``env_step`` twice does not move the cursor
        forward without ``env_next``).
        """
        global _LAST_VERDICT
        # Clear the module cache at entry. Only a *completed* verdict
        # should be visible to ``runtime.extract_outcome``; a stale
        # previous-episode verdict leaking through on a mid-step raise
        # would silently mis-attribute one episode's reward to another.
        _LAST_VERDICT = None

        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.last_result is not None and self._session.done:
            cached = dict(self._session.last_result)
            # Idempotent repeat: re-publish so fallback still works if
            # the agent calls env_step twice (the 2nd result_preview is
            # also truncated).
            _LAST_VERDICT = dict(cached)
            return cached

        sample = self._session.current()
        verdict = evaluate_response(
            prompt=sample["prompt"],
            instruction_id_list=sample["instruction_id_list"],
            kwargs_list=sample["kwargs"],
            response=answer,
        )
        # Reward = loose pass-rate at the prompt level. Mirrors the
        # paper's headline metric. Strict pass is exposed as a side
        # signal on the metrics dict so reflection loops can see when
        # the model is just one preamble away from passing strictly.
        reward = 1.0 if verdict.loose_pass else 0.0
        out: dict[str, Any] = {
            "task": "ifbench",
            "reward": reward,
            "done": True,
            "id": sample["id"],
            "split": self._session.split,
            "sample_index": self._session.idx,
            "prompt": sample["prompt"],
            "response": verdict.response,
            "instruction_id_list": list(verdict.instruction_id_list),
            "loose_pass": verdict.loose_pass,
            "strict_pass": verdict.strict_pass,
            "loose_per_instruction": list(verdict.loose_per_instruction),
            "strict_per_instruction": list(verdict.strict_per_instruction),
            "loose_score": float(sum(verdict.loose_per_instruction))
                / max(1, len(verdict.loose_per_instruction)),
            "strict_score": float(sum(verdict.strict_per_instruction))
                / max(1, len(verdict.strict_per_instruction)),
            "correct": bool(verdict.loose_pass),
        }
        self._session.idx += 1
        self._session.last_result = dict(out)
        # Publish the full verdict to the module cache *after* the
        # session state is updated, so a concurrent reader (there is
        # none today, but be explicit) always sees a consistent pair.
        _LAST_VERDICT = dict(out)
        return out

    def next_sample(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.done:
            raise IndexError("No next IFBench sample. Call env_reset().")
        return self.observe()


def get_last_verdict() -> dict[str, Any] | None:
    """Return a *copy* of the most recent completed ``step()`` verdict
    in this process, or ``None`` if no step has completed yet / the last
    step raised mid-way.

    Used by the runtime handler as a fallback when the trace's
    ``result_preview`` was truncated beyond JSON-recoverability.
    """
    return dict(_LAST_VERDICT) if _LAST_VERDICT else None


__all__ = [
    "IFBenchEnvironment",
    "DEFAULT_DATASET",
    "DEFAULT_SPLIT",
    "get_last_verdict",
]
