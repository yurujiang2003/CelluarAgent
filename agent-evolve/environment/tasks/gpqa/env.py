"""GPQA task environment adapter."""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment

DEFAULT_DATASET = "Idavidrein/gpqa"
DEFAULT_CONFIG = "gpqa_diamond"
CHOICE_LABELS = ("A", "B", "C", "D")
CONFIG_TO_LOCAL_FILE = {
    "gpqa_diamond": "gpqa_diamond.csv",
    "gpqa_main": "gpqa_main.csv",
    "gpqa_extended": "gpqa_extended.csv",
}
NON_QUESTION_CONFIGS = {
    "gpqa_experts": "gpqa_experts.csv is expert metadata, not a question-answer split.",
}


def _first_present(row: dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).casefold()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_local_dataset(path: Path, split: str, config: str = DEFAULT_CONFIG) -> list[dict[str, Any]]:
    if config in NON_QUESTION_CONFIGS:
        raise ValueError(
            f"Unsupported GPQA config {config!r}: {NON_QUESTION_CONFIGS[config]} "
            "Use one of: gpqa_diamond, gpqa_main, gpqa_extended."
        )

    if path.is_dir():
        config_file = CONFIG_TO_LOCAL_FILE.get(config, f"{config}.csv")
        candidates = [
            path / config_file,
            path / f"{config}.jsonl",
            path / f"{config}.json",
            path / f"gpqa_{split}.jsonl",
            path / f"{split}.jsonl",
            path / f"gpqa_{split}.json",
            path / f"{split}.json",
            path / f"gpqa_{split}.csv",
            path / f"{split}.csv",
        ]
        for candidate in candidates:
            if candidate.exists():
                return _load_local_dataset(candidate, split, config)
        expected = ", ".join(candidate.name for candidate in candidates)
        raise FileNotFoundError(
            f"No GPQA dataset file found under {path} for config={config!r}, split={split!r}. "
            f"Expected one of: {expected}"
        )

    if path.suffix == ".jsonl":
        return _load_jsonl(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if split in data and isinstance(data[split], list):
                return list(data[split])
            if "data" in data and isinstance(data["data"], list):
                return list(data["data"])
        if isinstance(data, list):
            return data
        raise ValueError(f"Unsupported GPQA JSON shape: {path}")
    if path.suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported GPQA dataset file type: {path}")


def _load_hf_dataset(dataset: str, config: str, split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    try:
        return list(load_dataset(dataset, config, split=split))
    except ValueError:
        # Some mirrors/custom datasets expose a single default config.
        return list(load_dataset(dataset, split=split))


def _format_sample(row: dict[str, Any], *, seed: int | None, idx: int) -> dict[str, Any]:
    question = _first_present(row, ("Question", "question", "prompt", "query"))
    correct = _first_present(row, ("Correct Answer", "correct_answer", "answer", "target"))
    incorrect = [
        _first_present(row, ("Incorrect Answer 1", "incorrect_answer_1", "incorrect1")),
        _first_present(row, ("Incorrect Answer 2", "incorrect_answer_2", "incorrect2")),
        _first_present(row, ("Incorrect Answer 3", "incorrect_answer_3", "incorrect3")),
    ]
    choices = [str(correct), *(str(x) for x in incorrect if x not in (None, ""))]

    explicit_choices = _first_present(row, ("choices", "options"), None)
    if isinstance(explicit_choices, list) and len(explicit_choices) >= 2:
        choices = [str(x) for x in explicit_choices]
        answer = _first_present(row, ("answer", "target", "Correct Answer", "correct_answer"), "")
        if isinstance(answer, int) and 0 <= answer < len(choices):
            correct = choices[answer]
        elif str(answer).strip() in CHOICE_LABELS:
            correct = choices[CHOICE_LABELS.index(str(answer).strip())]
        elif answer:
            correct = str(answer)

    if len(choices) < 2:
        raise ValueError("GPQA row must contain a question, correct answer, and answer choices.")

    rng = random.Random(None if seed is None else seed + idx)
    shuffled = list(choices)
    rng.shuffle(shuffled)
    gold_index = next(i for i, choice in enumerate(shuffled) if _normalize_text(choice) == _normalize_text(correct))

    return {
        "id": _first_present(row, ("Record ID", "id", "qid"), str(idx)),
        "question": str(question),
        "choices": [{"label": CHOICE_LABELS[i], "text": choice} for i, choice in enumerate(shuffled)],
        "gold_label": CHOICE_LABELS[gold_index],
        "gold_answer": shuffled[gold_index],
        "metadata": {
            "domain": _first_present(row, ("High-level domain", "domain"), ""),
            "subdomain": _first_present(row, ("Subdomain", "subdomain"), ""),
        },
    }


@dataclass
class _GPQASession:
    split: str
    samples: list[dict[str, Any]]
    idx: int = 0

    @property
    def done(self) -> bool:
        return self.idx >= len(self.samples)

    def current(self) -> dict[str, Any]:
        if self.done:
            raise IndexError("No current GPQA sample. Call env_reset().")
        return self.samples[self.idx]


class GPQAEnvironment(TaskEnvironment):
    """GPQA as a one-step multiple-choice QA environment."""

    def __init__(self, dataset_root: Path | None = None):
        self.dataset_root = dataset_root or (Path(__file__).resolve().parent / "dataset")
        self._cache: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        self._session: _GPQASession | None = None

    def _load_dataset(
        self,
        *,
        split: str,
        dataset: str,
        config: str,
        local_dataset: str | None,
    ) -> list[dict[str, Any]]:
        local_path = Path(local_dataset) if local_dataset else self.dataset_root
        if local_path.exists():
            return _load_local_dataset(local_path, split, config)

        key = (dataset, config, split)
        if key not in self._cache:
            self._cache[key] = _load_hf_dataset(dataset, config, split)
        return self._cache[key]

    def reset(
        self,
        *,
        split: str = "train",
        seed: int | None = None,
        shuffle: bool = True,
        limit: int | None = None,
        dataset: str = DEFAULT_DATASET,
        config: str = DEFAULT_CONFIG,
        local_dataset: str | None = None,
    ) -> dict[str, Any]:
        rows = self._load_dataset(
            split=split,
            dataset=dataset,
            config=config,
            local_dataset=local_dataset,
        )
        samples = [_format_sample(row, seed=seed, idx=i) for i, row in enumerate(rows)]
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(samples)
        if limit is not None:
            samples = samples[:limit]
        if not samples:
            raise RuntimeError("No GPQA samples loaded.")
        self._session = _GPQASession(split=split, samples=samples, idx=0)
        return self.observe()

    def observe(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        sample = self._session.current()
        return {
            "task": "gpqa",
            "split": self._session.split,
            "sample_index": self._session.idx,
            "id": sample["id"],
            "question": sample["question"],
            "choices": sample["choices"],
            "metadata": sample["metadata"],
        }

    def step(self, *, answer: str) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        sample = self._session.current()
        pred = self._parse_answer(answer, sample["choices"])
        gold = sample["gold_label"]
        reward = 1.0 if pred == gold else 0.0
        out = {
            "task": "gpqa",
            "reward": reward,
            "done": True,
            "gold": gold,
            "gold_answer": sample["gold_answer"],
            "pred": pred,
            "correct": bool(reward >= 1.0),
            "sample_index": self._session.idx,
            "split": self._session.split,
        }
        self._session.idx += 1
        return out

    def next_sample(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.done:
            raise IndexError("No next GPQA sample. Call env_reset().")
        return self.observe()

    @staticmethod
    def _parse_answer(answer: str, choices: list[dict[str, str]]) -> str | None:
        text = str(answer or "").strip()
        label_match = re.search(r"\b([A-D])\b", text, re.IGNORECASE)
        if label_match:
            return label_match.group(1).upper()
        normalized = _normalize_text(text)
        for choice in choices:
            if normalized == _normalize_text(choice["text"]):
                return choice["label"]
        for choice in choices:
            if _normalize_text(choice["text"]) in normalized:
                return choice["label"]
        return None


__all__ = ["GPQAEnvironment", "DEFAULT_DATASET", "DEFAULT_CONFIG"]
