"""StepGame task environment adapter."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import TaskEnvironment

RELATIONS = [
    "left",
    "right",
    "above",
    "below",
    "upper-left",
    "upper-right",
    "lower-left",
    "lower-right",
]

_LABEL_RE = re.compile(
    r"(upper-left|upper-right|lower-left|lower-right|left|right|above|below)",
    re.IGNORECASE,
)


def _parse_label(text: str) -> str | None:
    m = _LABEL_RE.search((text or "").strip())
    return m.group(1).lower() if m else None


@dataclass
class _StepGameSession:
    split: str
    samples: list[dict[str, Any]]
    idx: int = 0

    @property
    def done(self) -> bool:
        return self.idx >= len(self.samples)

    def current(self) -> dict[str, Any]:
        if self.done:
            raise IndexError("No current sample (session done). Call env_reset().")
        return self.samples[self.idx]


class StepGameEnvironment(TaskEnvironment):
    """StepGame as a one-step-per-question environment."""

    def __init__(self, dataset_root: Path):
        self.dataset_root = dataset_root
        self._session: _StepGameSession | None = None

    def reset(
        self,
        *,
        split: str,
        seed: int | None = None,
        shuffle: bool = True,
        limit: int | None = None,
    ) -> dict[str, Any]:
        jsonl = self.dataset_root / split / f"stepgame_{split}.jsonl"
        if not jsonl.exists():
            raise FileNotFoundError(f"Missing StepGame JSONL: {jsonl}")

        samples: list[dict[str, Any]] = []
        with jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                samples.append(json.loads(line))
                if limit is not None and len(samples) >= limit:
                    break

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(samples)

        self._session = _StepGameSession(split=split, samples=samples, idx=0)
        return self.observe()

    def observe(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        s = self._session.current()
        return {
            "task": "stepgame",
            "split": self._session.split,
            "sample_index": self._session.idx,
            "story": s.get("story", []),
            "question": s.get("question", ""),
            "options": RELATIONS,
            "k_hop": s.get("k_hop"),
        }

    def step(self, *, answer: str) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        s = self._session.current()
        gold = (s.get("label") or "").strip()
        pred = _parse_label(answer)
        reward = 1.0 if (pred is not None and pred == gold) else 0.0
        out = {
            "task": "stepgame",
            "reward": reward,
            "done": True,
            "gold": gold,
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
            raise IndexError("No next sample (session done). Call env_reset().")
        return self.observe()


def build_single_episode_task_prompt(split: str, seed: int, shuffle: bool = True) -> str:
    """Prompt template for one-question StepGame episodes via env tools."""
    shuffle_str = "true" if shuffle else "false"
    return (
        "You will solve exactly ONE StepGame problem using tools.\n"
        "Rules:\n"
        "- Use the env_* tools only.\n"
        "- Do NOT use bash/read/write/edit.\n"
        "- After env_step(answer=...), stop and output ONLY the predicted label.\n"
        "\n"
        "Workflow:\n"
        f"1) Call env_reset(task='stepgame', split='{split}', seed={seed}, shuffle={shuffle_str}, limit=1)\n"
        "2) Call env_observe() to get story+question+options.\n"
        "3) Decide one label from options.\n"
        "4) Call env_step(answer=YOUR_LABEL).\n"
        "5) Output ONLY YOUR_LABEL (lowercase).\n"
    )

