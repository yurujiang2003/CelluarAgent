"""Omni-MATH task environment adapter."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..base import TaskEnvironment

DEFAULT_DATASET = "KbsdJames/Omni-MATH"
DEFAULT_SPLIT = "test"


def _first_present(row: dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_local_dataset(path: Path, split: str) -> list[dict[str, Any]]:
    if path.is_dir():
        candidates = [
            path / "omni_math.jsonl",
            path / "omni_math.json",
            path / "omni_math.csv",
            path / f"omni_math_{split}.jsonl",
            path / f"omni_math_{split}.json",
            path / f"omni_math_{split}.csv",
            path / f"{split}.jsonl",
            path / f"{split}.json",
            path / f"{split}.csv",
        ]
        for candidate in candidates:
            if candidate.exists():
                return _load_local_dataset(candidate, split)
        expected = ", ".join(candidate.name for candidate in candidates)
        raise FileNotFoundError(f"No Omni-MATH dataset file found under {path}. Expected one of: {expected}")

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
        raise ValueError(f"Unsupported Omni-MATH JSON shape: {path}")
    if path.suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported Omni-MATH dataset file type: {path}")


def _load_hf_dataset(
    dataset: str,
    split: str,
    dataset_config: str | None = None,
) -> list[dict[str, Any]]:
    from datasets import load_dataset  # type: ignore[import-untyped]

    if dataset_config:
        return list(load_dataset(dataset, dataset_config, split=split))
    return list(load_dataset(dataset, split=split))


def _extract_braced(text: str, marker: str) -> str | None:
    start = text.rfind(marker)
    if start < 0:
        return None
    i = start + len(marker)
    if i >= len(text) or text[i] != "{":
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def _extract_final_answer(text: Any) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""

    for marker in (r"\boxed", r"\fbox"):
        boxed = _extract_braced(raw, marker)
        if boxed:
            return boxed

    patterns = [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*(.+)$",
        r"therefore[,:\s]+(.+)$",
        r"hence[,:\s]+(.+)$",
    ]
    for pattern in patterns:
        m = re.search(pattern, raw, flags=re.IGNORECASE | re.DOTALL)
        if m:
            return m.group(1).strip()

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return lines[-1] if lines else raw


def _normalize_answer(text: Any) -> str:
    answer = _extract_final_answer(text)
    answer = answer.strip().strip(".。")
    answer = re.sub(r"^\$+|\$+$", "", answer)
    answer = answer.replace(r"\left", "").replace(r"\right", "")
    answer = answer.replace(r"\,", "").replace(r"\;", "")
    answer = answer.replace(r"\text{", "").replace("}", "")
    answer = answer.replace("−", "-").replace("–", "-")
    answer = re.sub(r"\s+", "", answer)
    return answer.casefold()


def _strip_answer_wrappers(text: Any) -> str:
    answer = _extract_final_answer(text)
    answer = answer.strip().strip(".。")
    answer = re.sub(r"^\$+|\$+$", "", answer)
    answer = answer.replace(r"\left", "").replace(r"\right", "")
    return answer.strip()


def _drop_simple_lhs(text: str) -> str:
    """Treat short assignment-style answers like x=2 as the value 2."""
    stripped = text.strip()
    if stripped.count("=") != 1:
        return stripped
    lhs, rhs = [part.strip() for part in stripped.split("=", 1)]
    if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", lhs):
        return rhs
    return stripped


def _latex_to_plain_expr(text: str) -> str:
    expr = _drop_simple_lhs(text)
    expr = re.sub(r"\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", expr)
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
    expr = expr.replace("^", "**")
    expr = expr.replace(r"\cdot", "*").replace(r"\times", "*")
    expr = expr.replace(r"\pi", "pi")
    expr = expr.replace("{", "(").replace("}", ")")
    expr = re.sub(r"\\[a-zA-Z]+", "", expr)
    return expr.strip()


def _parse_float_answer(text: str) -> float | None:
    expr = _latex_to_plain_expr(text)
    expr = expr.replace(",", "")
    if not re.fullmatch(r"[0-9eE+\-*/().\s]+", expr):
        return None
    try:
        value = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - numeric-only regex above
    except Exception:
        return None
    if isinstance(value, (int, float)):
        try:
            value = float(value)
        except OverflowError:
            return None
    if isinstance(value, float) and math.isfinite(value):
        return float(value)
    return None


def _numeric_equivalent(pred: str, gold: str) -> bool:
    pred_value = _parse_float_answer(pred)
    gold_value = _parse_float_answer(gold)
    if pred_value is None or gold_value is None:
        return False
    return math.isclose(pred_value, gold_value, rel_tol=1e-9, abs_tol=1e-9)


def _sympy_equivalent(pred: str, gold: str) -> bool:
    try:
        from sympy import simplify  # type: ignore[import-not-found]
        from sympy.parsing.sympy_parser import (  # type: ignore[import-not-found]
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return False

    transformations = standard_transformations + (implicit_multiplication_application,)
    try:
        pred_expr = parse_expr(_latex_to_plain_expr(pred), transformations=transformations)
        gold_expr = parse_expr(_latex_to_plain_expr(gold), transformations=transformations)
    except Exception:
        return False

    try:
        return bool(simplify(pred_expr - gold_expr) == 0)
    except Exception:
        return False


def _answers_equivalent(pred: Any, gold: Any) -> tuple[bool, str]:
    pred_text = _strip_answer_wrappers(pred)
    gold_text = _strip_answer_wrappers(gold)
    pred_norm = _normalize_answer(pred_text)
    gold_norm = _normalize_answer(gold_text)
    if pred_norm and pred_norm == gold_norm:
        return True, "normalized_exact"
    if _numeric_equivalent(pred_text, gold_text):
        return True, "numeric_equivalent"
    if _sympy_equivalent(pred_text, gold_text):
        return True, "sympy_equivalent"
    return False, "no_match"


def _format_sample(row: dict[str, Any], idx: int) -> dict[str, Any]:
    problem = _first_present(row, ("problem", "question", "prompt"))
    answer = _first_present(row, ("answer", "target", "final_answer"))
    if not problem or answer in (None, ""):
        keys = ", ".join(sorted(row.keys()))
        raise ValueError(f"Omni-MATH row must contain problem and answer fields. Row keys: {keys}")
    return {
        "id": str(_first_present(row, ("id", "problem_id", "source_id"), idx)),
        "problem": str(problem),
        "gold_answer": str(answer),
        "solution": str(_first_present(row, ("solution", "rationale"), "")),
        "metadata": {
            "domain": _first_present(row, ("domain",), ""),
            "difficulty": _first_present(row, ("difficulty",), ""),
            "source": _first_present(row, ("source",), ""),
        },
    }


@dataclass
class _OmniMathSession:
    split: str
    samples: list[dict[str, Any]]
    idx: int = 0
    last_result: dict[str, Any] | None = None

    @property
    def done(self) -> bool:
        return self.idx >= len(self.samples)

    def current(self) -> dict[str, Any]:
        if self.done:
            raise IndexError("No current Omni-MATH sample. Call env_reset().")
        return self.samples[self.idx]


class OmniMathEnvironment(TaskEnvironment):
    """Omni-MATH as a one-step open-answer math environment."""

    def __init__(self, dataset_root: Path | None = None):
        self.dataset_root = dataset_root or (Path(__file__).resolve().parent / "dataset")
        self._cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._session: _OmniMathSession | None = None

    def _load_dataset(
        self,
        *,
        split: str,
        dataset: str,
        local_dataset: str | None,
    ) -> list[dict[str, Any]]:
        local_path = Path(local_dataset) if local_dataset else self.dataset_root
        if local_path.exists():
            return _load_local_dataset(local_path, split)

        key = (dataset, split)
        if key not in self._cache:
            self._cache[key] = _load_hf_dataset(dataset, split)
        return self._cache[key]

    def reset(
        self,
        *,
        split: str = DEFAULT_SPLIT,
        seed: int | None = None,
        shuffle: bool = True,
        limit: int | None = None,
        sample_index: int | None = None,
        dataset: str = DEFAULT_DATASET,
        local_dataset: str | None = None,
    ) -> dict[str, Any]:
        rows = self._load_dataset(split=split, dataset=dataset, local_dataset=local_dataset)
        samples: list[dict[str, Any]] = []
        skipped = 0
        for i, row in enumerate(rows):
            problem = _first_present(row, ("problem", "question", "prompt"))
            answer = _first_present(row, ("answer", "target", "final_answer"))
            if not problem or answer in (None, ""):
                skipped += 1
                continue
            samples.append(_format_sample(row, idx=i))
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(samples)
        if sample_index is not None:
            if sample_index < 0 or sample_index >= len(samples):
                raise IndexError(
                    f"Omni-MATH sample_index out of range: {sample_index} for split={split!r} "
                    f"with {len(samples)} samples"
                )
            samples = [samples[sample_index]]
        if limit is not None:
            samples = samples[:limit]
        if not samples:
            raise RuntimeError(f"No Omni-MATH samples loaded. Skipped {skipped} invalid row(s).")
        self._session = _OmniMathSession(split=split, samples=samples, idx=0)
        return self.observe()

    def observe(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        sample = self._session.current()
        return {
            "task": "omni_math",
            "split": self._session.split,
            "sample_index": self._session.idx,
            "id": sample["id"],
            "problem": sample["problem"],
            "metadata": sample["metadata"],
            "answer_format": "Submit only the final mathematical answer, preferably boxed.",
        }

    def step(self, *, answer: str) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.done and self._session.last_result is not None:
            return dict(self._session.last_result)
        sample = self._session.current()
        pred = _extract_final_answer(answer)
        correct, match_method = _answers_equivalent(pred, sample["gold_answer"])
        reward = 1.0 if correct else 0.0
        out = {
            "task": "omni_math",
            "reward": reward,
            "done": True,
            "gold": sample["gold_answer"],
            "pred": pred,
            "correct": correct,
            "match_method": match_method,
            "sample_index": self._session.idx,
            "split": self._session.split,
            "metadata": sample["metadata"],
        }
        self._session.idx += 1
        self._session.last_result = dict(out)
        return out

    def next_sample(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Environment not initialized. Call env_reset().")
        if self._session.done:
            raise IndexError("No next Omni-MATH sample. Call env_reset().")
        return self.observe()


__all__ = ["OmniMathEnvironment", "DEFAULT_DATASET", "DEFAULT_SPLIT"]
