"""AlpacaEval task environment adapter.

ONE class, TWO variants:
- ``alpaca_eval``    → reference outputs from ``text-davinci-003``
                       (the original AlpacaEval 1.0 baseline).
- ``alpaca_eval_2``  → reference outputs from ``gpt-4-1106-preview``
                       (the AlpacaEval 2.0 baseline; significantly
                       harder because the bar is much higher).

Both variants share:
- the SAME 805 prompts (or the SAME 100-prompt seeded slice we use
  for the OOD eval),
- the SAME judge prompt (classifier-style, "m" vs "M"),
- the SAME env / runtime / tool-library plumbing,
- the SAME ``BenchmarkAdapter`` skeleton.

The only difference between the two variants is the reference output
text passed to the judge — that's it. The ``variant`` arg pins
which reference set to load; the rest is identical.

Single-turn flow (mirrors IFBench / IFEval):
- ``reset`` loads one prompt from a local JSONL split.
- The agent reads the prompt via ``env_observe`` and must produce a
  single response that beats the reference.
- ``env_step(answer=…)`` calls the judge LLM and returns a verdict
  (win=1.0 / lose=0.0 / parse-fail-tie=0.5).
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment
from .judge import JudgeVerdict, judge_pair

# Both variants share the same source dataset; only the reference
# output column changes.
_DEFAULT_DATASET = "tatsu-lab/alpaca_eval"

# Reference-output dataset slugs, used to pick the right local split
# file based on the variant. The upstream HF JSON files we mirror are
# ``alpaca_eval.json`` (davinci) and ``alpaca_eval_gpt4_baseline.json``
# (gpt-4-turbo); the prep script renames them to the ``..._upstream.json``
# suffix to mirror IFBench's vendored-upstream convention.
_VARIANT_REFERENCE_NAME = {
    "alpaca_eval": "text_davinci_003",
    "alpaca_eval_2": "gpt4_1106_preview",
}

# Per-process verdict cache, same pattern as IFBench — see
# ``ifbench/env.py:_LAST_VERDICT`` for the full rationale.
_LAST_VERDICT_BY_TASK: dict[str, dict[str, Any]] = {}


def _filename_candidates(variant: str, split: str) -> list[str]:
    """Generate disk-filename candidates for ``split`` under ``variant``.

    Convention:
        - ``<variant>_<split>.jsonl``  (preferred)
        - ``<split>.jsonl``           (legacy / single-variant trees)
    Plus, for ``split=='full'``, also accept ``<variant>_upstream.jsonl``
    so the eval can run on the entire 805-prompt pool when desired.
    """
    candidates = [
        f"{variant}_{split}.jsonl",
        f"{split}.jsonl",
    ]
    if split == "full":
        candidates.append(f"{variant}_full.jsonl")
        candidates.append(f"{variant}_upstream.jsonl")
    return candidates


def _resolve_split_path(root: Path, variant: str, split: str) -> Path:
    if root.is_file():
        return root
    for name in _filename_candidates(variant, split):
        candidate = root / name
        if candidate.exists():
            return candidate
    expected = ", ".join(_filename_candidates(variant, split))
    raise FileNotFoundError(
        f"No AlpacaEval dataset file found for variant={variant!r} "
        f"split={split!r} under {root}. Expected one of: {expected}. "
        f"Run: python environment/tasks/alpaca_eval/scripts/prepare_alpaca_eval_dataset.py"
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _format_sample(row: dict[str, Any], idx: int) -> dict[str, Any]:
    """Normalize one upstream row to our internal schema.

    Each row carries:
        - ``id``: stable identifier (``<source_dataset>:<row_idx>`` if
                  upstream had no id).
        - ``instruction``: the user-visible prompt.
        - ``reference_output``: the precomputed reference response.
        - ``reference_generator``: the model that produced the
          reference (for transparency in result JSONs).
        - ``source_dataset``: the AlpacaEval sub-split tag
          (``helpful_base``, ``selfinstruct``, ``oasst``, ``vicuna``,
          ``koala``).
    """
    raw_id = row.get("id") if row.get("id") not in (None, "") else f"idx_{idx}"
    return {
        "id": str(raw_id),
        "instruction": str(row.get("instruction", "")),
        "reference_output": str(row.get("reference_output", row.get("output", ""))),
        "reference_generator": str(
            row.get("reference_generator", row.get("generator", ""))
        ),
        "source_dataset": str(row.get("source_dataset", row.get("dataset", ""))),
        "metadata": {
            "id": str(raw_id),
            "source_dataset": str(row.get("source_dataset", row.get("dataset", ""))),
        },
    }


@dataclass
class _AlpacaSession:
    variant: str
    split: str
    samples: list[dict[str, Any]]
    idx: int = 0
    last_result: dict[str, Any] | None = None

    @property
    def done(self) -> bool:
        return self.idx >= len(self.samples)

    def current(self) -> dict[str, Any]:
        if self.done:
            raise IndexError("No current AlpacaEval sample. Call env_reset().")
        return self.samples[self.idx]


_ANSWER_FORMAT_HINT = (
    "Output ONLY your full natural-language reply to the user's instruction. "
    "Do NOT include any meta commentary about being judged, no JSON wrapping, "
    "no role tags. The judge LLM will compare your reply directly against a "
    "precomputed reference response."
)


class AlpacaEvalEnvironment(TaskEnvironment):
    """AlpacaEval as a one-step head-to-head environment.

    Note: this single class powers BOTH the ``alpaca_eval`` and
    ``alpaca_eval_2`` registry entries. The ``variant`` arg (set
    either via the constructor or via the ``ALPACAEVAL_VARIANT`` env
    var, the latter taking precedence so subprocess workers honour
    the BenchmarkAdapter's pin) selects which reference set to load.
    """

    def __init__(
        self,
        *,
        variant: str = "alpaca_eval",
        dataset_root: Path | None = None,
    ):
        self.variant = variant
        self.dataset_root = dataset_root or (Path(__file__).resolve().parent / "dataset")
        self._cache: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self._session: _AlpacaSession | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _resolve_variant(self, override: str | None) -> str:
        if override:
            return override
        env_v = os.getenv("ALPACAEVAL_VARIANT", "").strip()
        if env_v:
            return env_v
        return self.variant

    def _load_dataset(
        self,
        *,
        variant: str,
        split: str,
        local_dataset: str | None,
    ) -> list[dict[str, Any]]:
        local_path = Path(local_dataset).expanduser() if local_dataset else self.dataset_root
        path = _resolve_split_path(local_path, variant, split)
        key = (str(path), variant, split)
        if key not in self._cache:
            self._cache[key] = _load_jsonl(path)
        return self._cache[key]

    # ------------------------------------------------------------------
    # TaskEnvironment API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        split: str = "test",
        seed: int | None = None,
        shuffle: bool = False,
        limit: int | None = None,
        dataset: str = _DEFAULT_DATASET,
        local_dataset: str | None = None,
        variant: str | None = None,
    ) -> dict[str, Any]:
        """Initialize a session over the requested split.

        Same deterministic ``(seed, shuffle, limit)`` semantics as the
        IFBench / IFEval envs so the BenchmarkAdapter and the runtime
        handler treat all three benchmarks uniformly.
        """
        active_variant = self._resolve_variant(variant)
        rows = self._load_dataset(
            variant=active_variant, split=split, local_dataset=local_dataset
        )
        samples = [_format_sample(row, idx=i) for i, row in enumerate(rows)]
        if not samples:
            raise RuntimeError(
                f"No AlpacaEval samples loaded for variant={active_variant!r} "
                f"split={split!r}."
            )
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(samples)
        elif seed is not None:
            offset = int(seed) % len(samples)
            samples = samples[offset:] + samples[:offset]
        if limit is not None:
            samples = samples[: max(0, int(limit))]
        if not samples:
            raise RuntimeError(f"No AlpacaEval samples after limit={limit!r}.")
        self._session = _AlpacaSession(
            variant=active_variant, split=split, samples=samples, idx=0
        )
        return self.observe()

    def observe(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        sample = self._session.current()
        return {
            "task": self._session.variant,
            "split": self._session.split,
            "sample_index": self._session.idx,
            "id": sample["id"],
            "instruction": sample["instruction"],
            "source_dataset": sample["source_dataset"],
            "reference_generator": sample["reference_generator"],
            "answer_format": _ANSWER_FORMAT_HINT,
            "metadata": dict(sample["metadata"]),
        }

    def step(self, *, answer: str) -> dict[str, Any]:
        """Score an answer by running the LLM judge.

        Returns the same flat dict for every call (idempotent on
        repeats — the second call returns the cached last result so an
        agent that calls ``env_step`` twice does not move the cursor
        forward without ``env_next``).
        """
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")

        active_variant = self._session.variant
        # Clear the per-task cache at entry (see the IFBench
        # ``_LAST_VERDICT`` invariant comment for the reason).
        _LAST_VERDICT_BY_TASK.pop(active_variant, None)

        if self._session.last_result is not None and self._session.done:
            cached = dict(self._session.last_result)
            _LAST_VERDICT_BY_TASK[active_variant] = dict(cached)
            return cached

        sample = self._session.current()
        agent_output = answer if isinstance(answer, str) else ""

        # Empty agent answer → automatic loss (0.0). Spending an LLM
        # judge call to confirm this would be a waste; just like the
        # IFBench env we shortcut on degenerate input.
        if not agent_output.strip():
            verdict = JudgeVerdict(
                preferred="reference",
                win=0.0,
                side_for_agent="m",
                judge_model="<skipped>",
                judge_raw="",
                judge_error="empty agent response",
                elapsed_s=0.0,
            )
        else:
            # ``side_seed`` derives from the sample id + variant so a
            # single (variant, sample) pair always gets the same side
            # assignment across re-runs — important for cache locality
            # and reproducibility.
            side_seed = abs(hash((active_variant, sample["id"]))) % (2**31)
            verdict = judge_pair(
                instruction=sample["instruction"],
                agent_output=agent_output,
                reference_output=sample["reference_output"],
                side_seed=side_seed,
            )

        out: dict[str, Any] = {
            "task": active_variant,
            "reward": float(verdict.win),
            "done": True,
            "id": sample["id"],
            "split": self._session.split,
            "sample_index": self._session.idx,
            "instruction": sample["instruction"],
            "agent_output": agent_output,
            "reference_output": sample["reference_output"],
            "reference_generator": sample["reference_generator"],
            "source_dataset": sample["source_dataset"],
            "judge_model": verdict.judge_model,
            "judge_raw": verdict.judge_raw,
            "judge_error": verdict.judge_error,
            "judge_elapsed_s": round(verdict.elapsed_s, 3),
            "side_for_agent": verdict.side_for_agent,
            "preferred": verdict.preferred,
            "win": float(verdict.win),
            "correct": float(verdict.win) >= 1.0,
        }
        self._session.idx += 1
        self._session.last_result = dict(out)
        _LAST_VERDICT_BY_TASK[active_variant] = dict(out)
        return out

    def next_sample(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.done:
            raise IndexError("No next AlpacaEval sample. Call env_reset().")
        return self.observe()


def get_last_verdict(task: str) -> dict[str, Any] | None:
    """Return a *copy* of the most recent completed ``step()`` verdict
    for the requested task variant in this process, or ``None``.
    """
    cached = _LAST_VERDICT_BY_TASK.get(task)
    return dict(cached) if cached else None


__all__ = [
    "AlpacaEvalEnvironment",
    "_DEFAULT_DATASET",
    "_VARIANT_REFERENCE_NAME",
    "get_last_verdict",
]
