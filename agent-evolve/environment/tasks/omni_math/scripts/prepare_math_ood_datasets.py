#!/usr/bin/env python3
"""Download math OOD benchmark splits once and export local JSONL files.

The eval wrappers can then point at these files via *_LOCAL_DATASET and avoid
reconnecting to HuggingFace on every sweep.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset  # type: ignore[import-untyped]

MODULE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = MODULE_DIR / "ood_dataset"
MATH_CONFIGS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

logger = logging.getLogger("prepare_math_ood")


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


def _extract_answer(text: Any) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    if "####" in raw:
        return raw.rsplit("####", 1)[1].strip()
    for marker in (r"\boxed", r"\fbox"):
        boxed = _extract_braced(raw, marker)
        if boxed:
            return boxed
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return lines[-1] if lines else raw


def _first_present(row: dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _normalize_answer_value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item not in (None, ""))
    return _extract_answer(value)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _hf_commit_sha(dataset: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(dataset).sha
    except Exception as exc:
        logger.warning("Could not fetch HF commit SHA for %s: %s", dataset, exc)
        return None


def prepare_gsm8k(out_dir: Path) -> dict[str, Any]:
    dataset = "openai/gsm8k"
    config = "main"
    split = "test"
    logger.info("Loading %s config=%s split=%s", dataset, config, split)
    rows: list[dict[str, Any]] = []
    for i, raw in enumerate(load_dataset(dataset, config, split=split)):
        answer = _extract_answer(raw.get("answer", ""))
        rows.append(
            {
                "id": f"gsm8k_test_{i}",
                "problem": raw.get("question", ""),
                "answer": answer,
                "source_solution": raw.get("answer", ""),
                "source": "gsm8k",
            }
        )
    path = out_dir / "gsm8k_test.jsonl"
    _write_jsonl(path, rows)
    return {
        "dataset": dataset,
        "config": config,
        "split": split,
        "rows": len(rows),
        "path": str(path),
        "hf_commit_sha": _hf_commit_sha(dataset),
    }


def prepare_math(out_dir: Path) -> dict[str, Any]:
    dataset = "EleutherAI/hendrycks_math"
    split = "test"
    rows: list[dict[str, Any]] = []
    for config in MATH_CONFIGS:
        logger.info("Loading %s config=%s split=%s", dataset, config, split)
        for i, raw in enumerate(load_dataset(dataset, config, split=split)):
            solution = raw.get("solution", "")
            rows.append(
                {
                    "id": f"math_{config}_test_{i}",
                    "problem": raw.get("problem", ""),
                    "answer": _extract_answer(solution),
                    "solution": solution,
                    "subject": config,
                    "level": raw.get("level", ""),
                    "source": "hendrycks_math",
                }
            )
    path = out_dir / "math_test.jsonl"
    _write_jsonl(path, rows)
    return {
        "dataset": dataset,
        "config": "all",
        "split": split,
        "configs": list(MATH_CONFIGS),
        "rows": len(rows),
        "path": str(path),
        "hf_commit_sha": _hf_commit_sha(dataset),
    }


def prepare_aime(out_dir: Path) -> dict[str, Any]:
    dataset = "AI-MO/aimo-validation-aime"
    split = "train"
    logger.info("Loading %s split=%s", dataset, split)
    rows: list[dict[str, Any]] = []
    for i, raw in enumerate(load_dataset(dataset, split=split)):
        rows.append(
            {
                "id": str(raw.get("id") or raw.get("problem_id") or f"aime_{i}"),
                "problem": raw.get("problem", raw.get("question", "")),
                "answer": _extract_answer(raw.get("answer", raw.get("target", ""))),
                "year": raw.get("year", ""),
                "source": "aime",
            }
        )
    path = out_dir / "aime_train.jsonl"
    _write_jsonl(path, rows)
    return {
        "dataset": dataset,
        "config": "default",
        "split": split,
        "rows": len(rows),
        "path": str(path),
        "hf_commit_sha": _hf_commit_sha(dataset),
    }


def prepare_olympiadbench(out_dir: Path) -> dict[str, Any]:
    dataset = "knoveleng/OlympiadBench"
    split = "train"
    logger.info("Loading %s split=%s", dataset, split)
    rows: list[dict[str, Any]] = []
    for i, raw in enumerate(load_dataset(dataset, split=split)):
        row = dict(raw)
        answer = _normalize_answer_value(_first_present(row, ("final_answer", "answer")))
        problem = _first_present(row, ("question", "problem", "prompt"))
        if not problem or not answer:
            continue
        rows.append(
            {
                "id": str(_first_present(row, ("id", "problem_id"), f"olympiadbench_{i}")),
                "problem": problem,
                "answer": answer,
                "solution": _first_present(row, ("solution",), ""),
                "subject": _first_present(row, ("subject", "subfield"), ""),
                "source": "olympiadbench",
            }
        )
    path = out_dir / "olympiadbench_train.jsonl"
    _write_jsonl(path, rows)
    return {
        "dataset": dataset,
        "config": "default",
        "split": split,
        "rows": len(rows),
        "path": str(path),
        "hf_commit_sha": _hf_commit_sha(dataset),
    }


def prepare_numinamath(out_dir: Path, *, max_rows: int) -> dict[str, Any]:
    dataset = "AI-MO/NuminaMath-1.5"
    split = "train"
    logger.info("Loading %s split=%s max_rows=%s", dataset, split, max_rows or "all")
    rows: list[dict[str, Any]] = []
    # Streaming avoids materializing the full NuminaMath corpus when a fixed
    # OOD sample is enough for repeated snapshot sweeps.
    for i, raw in enumerate(load_dataset(dataset, split=split, streaming=True)):
        row = dict(raw)
        answer = _normalize_answer_value(_first_present(row, ("answer", "final_answer", "target")))
        answer_norm = answer.strip().casefold()
        if not answer or answer_norm in {"proof", "notfound", "not found", "none", "null"}:
            continue
        problem = _first_present(row, ("problem", "question", "prompt"))
        if not problem:
            continue
        rows.append(
            {
                "id": str(_first_present(row, ("id", "problem_id"), f"numinamath_{i}")),
                "problem": problem,
                "answer": answer,
                "solution": _first_present(row, ("solution", "rationale"), ""),
                "subject": _first_present(row, ("topic", "subject"), ""),
                "problem_type": _first_present(row, ("problem_type", "type"), ""),
                "source": "numinamath",
            }
        )
        if max_rows > 0 and len(rows) >= max_rows:
            break
    path = out_dir / "numinamath_train.jsonl"
    _write_jsonl(path, rows)
    return {
        "dataset": dataset,
        "config": "default",
        "split": split,
        "rows": len(rows),
        "path": str(path),
        "max_rows": max_rows,
        "hf_commit_sha": _hf_commit_sha(dataset),
    }


def prepare_svamp(out_dir: Path) -> dict[str, Any]:
    dataset = "MU-NLPC/Calc-svamp"
    split = "test"
    logger.info("Loading %s split=%s", dataset, split)
    rows: list[dict[str, Any]] = []
    for i, raw in enumerate(load_dataset(dataset, split=split)):
        row = dict(raw)
        problem = _first_present(row, ("question", "problem", "prompt"))
        answer = _normalize_answer_value(_first_present(row, ("answer", "result", "target")))
        if not problem or not answer:
            continue
        rows.append(
            {
                "id": str(_first_present(row, ("id", "problem_id"), f"svamp_{i}")),
                "problem": problem,
                "answer": answer,
                "equation": _first_present(row, ("equation",), ""),
                "source": "svamp",
            }
        )
    path = out_dir / "svamp_test.jsonl"
    _write_jsonl(path, rows)
    return {
        "dataset": dataset,
        "config": "default",
        "split": split,
        "rows": len(rows),
        "path": str(path),
        "hf_commit_sha": _hf_commit_sha(dataset),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["math", "aime", "olympiadbench", "numinamath", "svamp"],
        choices=["gsm8k", "math", "aime", "olympiadbench", "numinamath", "svamp"],
    )
    parser.add_argument(
        "--numinamath-max-rows",
        type=int,
        default=5000,
        help="Maximum valid NuminaMath rows to export. Use 0 to export all valid rows.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmarks": {},
    }
    if "gsm8k" in args.benchmarks:
        manifest["benchmarks"]["gsm8k"] = prepare_gsm8k(args.out_dir)
    if "math" in args.benchmarks:
        manifest["benchmarks"]["math"] = prepare_math(args.out_dir)
    if "aime" in args.benchmarks:
        manifest["benchmarks"]["aime"] = prepare_aime(args.out_dir)
    if "olympiadbench" in args.benchmarks:
        manifest["benchmarks"]["olympiadbench"] = prepare_olympiadbench(args.out_dir)
    if "numinamath" in args.benchmarks:
        manifest["benchmarks"]["numinamath"] = prepare_numinamath(
            args.out_dir,
            max_rows=args.numinamath_max_rows,
        )
    if "svamp" in args.benchmarks:
        manifest["benchmarks"]["svamp"] = prepare_svamp(args.out_dir)

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Done. Manifest: %s", manifest_path)


if __name__ == "__main__":
    main()
