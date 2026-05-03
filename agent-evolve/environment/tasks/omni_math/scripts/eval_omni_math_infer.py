#!/usr/bin/env python3
"""Direct Omni-MATH inference/evaluation with preloaded learned skills.

This bypasses the env_* tool loop entirely: load a skill snapshot, preload its
learned markdown into the system prompt, ask the model one problem at a time,
write JSONL outputs, then evaluate the saved inference file.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.llm_provider import ChatCompletionParams, get_llm_provider  # noqa: E402
from agent.skills import SkillLoader  # noqa: E402
from environment.tasks.omni_math.env import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_SPLIT,
    _answers_equivalent,
    _extract_final_answer,
    _first_present,
    _load_hf_dataset,
    _load_local_dataset,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_rows(
    *,
    split: str,
    dataset: str,
    dataset_config: str | None,
    local_dataset: str | None,
) -> list[dict[str, Any]]:
    local_path = Path(local_dataset) if local_dataset else None
    if local_path is None and dataset == DEFAULT_DATASET:
        local_path = PROJECT_ROOT / "environment/tasks/omni_math/dataset"
    if local_path is not None and local_path.exists():
        return _load_local_dataset(local_path, split)
    return _load_hf_dataset(dataset, split, dataset_config=dataset_config)


def _default_rule_root() -> Path | None:
    candidates = [
        str(PROJECT_ROOT / "environment/tasks/omni_math/rule_eval"),
        os.getenv("OMNI_MATH_RULE_ROOT"),
        str(PROJECT_ROOT.parent / "omni-math-rule"),
        "/tmp/omni-math-rule",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if (path / "evaluation/grader.py").exists():
            return path.resolve()
        if (path / "grader.py").exists():
            return path.resolve()
    return None


def _rule_dataset_dir(rule_root: Path | None) -> str | None:
    if rule_root is None:
        return None
    data_dir = rule_root / "evaluation/data/omni_math_rule"
    if not data_dir.exists():
        data_dir = rule_root / "data/omni_math_rule"
    return str(data_dir) if data_dir.exists() else None


def _load_rule_math_equal(rule_root: Path):
    eval_dir = rule_root / "evaluation" if (rule_root / "evaluation/grader.py").exists() else rule_root
    latex_dir = eval_dir / "latex2sympy"
    for path in (str(eval_dir), str(latex_dir)):
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        import latex2sympy2  # noqa: F401
    except ModuleNotFoundError as exc:
        missing_name = getattr(exc, "name", None)
        if missing_name == "antlr4":
            requirements_path = (
                PROJECT_ROOT
                / "environment/tasks/omni_math/rule_eval/latex2sympy/requirements.txt"
            )
            raise SystemExit(
                "Omni-MATH rule evaluation requires the Python package "
                "`antlr4-python3-runtime==4.11.1`.\n"
                f"Install it in the active environment, for example:\n"
                f"  pip install -r {requirements_path}\n"
                "Then rerun the evaluation."
            ) from exc
        raise
    except Exception:
        stub = types.ModuleType("latex2sympy2")

        def _missing_latex2sympy(expr: str):
            raise RuntimeError("latex2sympy2 unavailable")

        stub.latex2sympy = _missing_latex2sympy
        sys.modules["latex2sympy2"] = stub
    from grader import math_equal  # type: ignore[import-not-found]

    return math_equal


def _gold_answer_from_row(row: dict[str, Any]) -> str:
    answer = _first_present(row, ("answer", "target", "final_answer", "gold", "label"), None)
    if answer not in (None, ""):
        return _extract_final_answer(answer)
    solution = _first_present(row, ("solution", "rationale"), None)
    if solution not in (None, ""):
        return _extract_final_answer(solution)
    return ""


def _valid_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        problem = _first_present(row, ("problem", "question", "prompt"))
        answer = _gold_answer_from_row(row)
        if not problem or answer in (None, ""):
            continue
        samples.append(
            {
                "id": str(_first_present(row, ("id", "problem_id", "source_id"), i)),
                "problem": str(problem),
                "gold_answer": str(answer),
                "metadata": {
                    "domain": _first_present(row, ("domain",), ""),
                    "difficulty": _first_present(row, ("difficulty",), ""),
                    "source": _first_present(row, ("source",), ""),
                    "subject": _first_present(row, ("subject", "type", "category"), ""),
                    "level": _first_present(row, ("level",), ""),
                    "year": _first_present(row, ("year",), ""),
                },
            }
        )
    return samples


def _select_samples(
    samples: list[dict[str, Any]],
    *,
    episodes: int,
    seed: int,
    shuffle: bool,
    start_index: int = 0,
) -> list[dict[str, Any]]:
    selected = list(samples)
    if shuffle:
        random.Random(seed).shuffle(selected)
    start = max(0, start_index)
    if episodes < 0:
        return selected[start:]
    return selected[start : start + episodes]


def _normalize_skills_dir(skills_dir: Path | None) -> Path | None:
    if skills_dir is None:
        return None
    if skills_dir.name == "learned" and skills_dir.parent.exists():
        return skills_dir.parent
    return skills_dir


def _system_prompt(skills_dir: Path | None, *, task_name: str) -> tuple[str, list[str]]:
    base = (
        f"You are solving {task_name} math problems.\n"
        "Use the preloaded learned skills when relevant.\n"
        "Keep your reasoning concise enough to leave room for the final answer.\n"
        "Your response must end with exactly one line in this format:\n"
        "final answer: <answer>\n"
        "Do not put commentary after the final answer line."
    )
    if not skills_dir:
        return base, []

    loader = SkillLoader(skills_dir=_normalize_skills_dir(skills_dir))
    learned_names = [name for name, skill in loader.skills.items() if skill["layer"] == "learned"]
    return (
        f"{base}\n\nPreloaded learned skills:\n{loader.get_full_context(layer='learned')}",
        learned_names,
    )


def _user_prompt(sample: dict[str, Any]) -> str:
    return (
        "Solve this problem concisely. Your last line must be `final answer: <answer>`.\n\n"
        f"Problem:\n{sample['problem']}"
    )


def _retry_user_prompt(sample: dict[str, Any]) -> str:
    return (
        "Return only the final answer for this problem. Do not include reasoning.\n"
        "Use exactly this format: final answer: <answer>\n\n"
        f"Problem:\n{sample['problem']}"
    )


def _clip_for_print(text: str, limit: int) -> str:
    text = str(text or "")
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _extract_tagged_final_answer(raw: str) -> str:
    matches = re.findall(r"(?im)^\s*final\s+answer\s*:\s*(.+?)\s*$", raw or "")
    if matches:
        return matches[-1].strip()
    return _extract_final_answer(raw)


def _parse_judge_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("judge response is not a JSON object")
    return data


def _judge_equivalent(
    provider: Any,
    *,
    judge_model: str,
    problem: str,
    pred: str,
    gold: str,
    max_tokens: int,
) -> tuple[bool, str, str]:
    prompt = (
        "You are a strict math answer equivalence judge.\n"
        "Decide whether the predicted final answer is mathematically equivalent "
        "to the reference answer for the given problem.\n"
        "Ignore formatting differences such as LaTeX wrappers, boxed notation, "
        "whitespace, or equivalent algebraic forms.\n"
        "Return only JSON with keys: equivalent (boolean), reason (string).\n\n"
        f"Problem:\n{problem}\n\n"
        f"Reference answer:\n{gold}\n\n"
        f"Predicted answer:\n{pred}"
    )
    resp = provider.chat_completions_create(
        ChatCompletionParams(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            tools=None,
            max_tokens=max_tokens,
        )
    )
    raw = resp.message.content or ""
    try:
        data = _parse_judge_json(raw)
    except Exception as exc:
        raise ValueError(
            f"Could not parse judge JSON: {exc}; "
            f"finish_reason={resp.finish_reason}; chars={len(raw)}; raw={raw!r}"
        ) from exc
    return bool(data.get("equivalent", False)), str(data.get("reason", "")), raw


def _iter_chunks(items: list[Any], chunk_size: int) -> list[list[Any]]:
    if chunk_size <= 1:
        return [[item] for item in items]
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _run_inference_sample(
    *,
    ep: int,
    total: int,
    sample: dict[str, Any],
    provider: Any,
    model: str,
    system_prompt: str,
    max_tokens: int,
    retry_empty: bool,
    retry_max_tokens: int,
    save_problems: bool,
) -> tuple[dict[str, Any], list[str]]:
    start = time.time()
    resp = provider.chat_completions_create(
        ChatCompletionParams(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _user_prompt(sample)},
            ],
            tools=None,
            max_tokens=max_tokens,
        )
    )
    raw_answer = resp.message.content or ""
    retried_empty_answer = False
    if not raw_answer.strip() and resp.finish_reason == "length" and retry_empty:
        retried_empty_answer = True
        resp = provider.chat_completions_create(
            ChatCompletionParams(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": _retry_user_prompt(sample)},
                ],
                tools=None,
                max_tokens=retry_max_tokens,
            )
        )
        raw_answer = resp.message.content or ""
    pred = _extract_tagged_final_answer(raw_answer)
    record = {
        "episode_id": ep,
        "id": sample["id"],
        "timestamp": _now_iso(),
        "duration_sec": round(time.time() - start, 3),
        "metadata": sample["metadata"],
        "problem": sample["problem"] if save_problems else None,
        "gold": sample["gold_answer"],
        "raw_answer": raw_answer,
        "pred": pred,
        "retried_empty_answer": retried_empty_answer,
    }
    output_lines = [
        "\n--- LLM output ---",
        f"[episode={ep}/{total} finish_reason={resp.finish_reason} chars={len(raw_answer)}]",
    ]
    if retried_empty_answer:
        output_lines.append("[retried after empty length response]")
    if not raw_answer.strip():
        output_lines.append(
            "[empty content: if finish_reason=length, increase MAX_TOKENS "
            "or lower OPENROUTER_REASONING_MAX_TOKENS]"
        )
    output_lines.extend([raw_answer, "--- Parsed final answer ---", pred])
    return record, output_lines


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")
    except Exception:
        pass

    rule_root = args.rule_eval_root.expanduser().resolve() if args.rule_eval_root else _default_rule_root()
    local_dataset = args.local_dataset
    if args.eval_method == "rule" and not local_dataset:
        local_dataset = _rule_dataset_dir(rule_root)
        if local_dataset:
            print(f"Using Omni-MATH-Rule dataset: {local_dataset}")

    rows = _load_rows(
        split=args.split,
        dataset=args.dataset,
        dataset_config=args.dataset_config,
        local_dataset=local_dataset,
    )
    samples = _valid_samples(rows)
    selected = _select_samples(
        samples,
        episodes=args.episodes,
        seed=args.seed,
        shuffle=args.shuffle,
        start_index=args.start_index,
    )
    if not selected:
        raise SystemExit("No valid Omni-MATH samples selected.")

    skills_dir = _normalize_skills_dir(args.skills_dir.expanduser().resolve()) if args.skills_dir else None
    system_prompt, learned_names = _system_prompt(skills_dir, task_name=args.task_name)
    provider = get_llm_provider()
    model = os.getenv("MODEL_ID", "gpt-4o")
    judge_model = args.judge_model
    requested_eval_method = args.eval_method
    active_eval_method = requested_eval_method
    rule_math_equal = None
    if args.eval_method == "rule":
        if rule_root is None:
            if args.allow_missing_rule_eval:
                print(
                    "WARNING: Rule evaluation requested but omni-math-rule was not found. "
                    "Set OMNI_MATH_RULE_ROOT=/path/to/omni-math-rule. "
                    "Proceeding with inference only.",
                    flush=True,
                )
                active_eval_method = "none"
            else:
                raise SystemExit(
                    "Rule evaluation requested but omni-math-rule was not found. "
                    "Set OMNI_MATH_RULE_ROOT=/path/to/omni-math-rule."
                )
        else:
            rule_math_equal = _load_rule_math_equal(rule_root)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    inference_path = args.output_dir / "inference.jsonl"
    episodes_path = args.output_dir / "episodes.jsonl"
    summary_path = args.output_dir / "summary.json"
    parallel_batch_size = max(1, args.parallel_batch_size)

    total_start = time.time()
    with inference_path.open("w", encoding="utf-8") as f:
        for chunk in _iter_chunks(list(enumerate(selected, start=1)), parallel_batch_size):
            if parallel_batch_size == 1:
                results = [
                    _run_inference_sample(
                        ep=ep,
                        total=len(selected),
                        sample=sample,
                        provider=provider,
                        model=model,
                        system_prompt=system_prompt,
                        max_tokens=args.max_tokens,
                        retry_empty=args.retry_empty,
                        retry_max_tokens=args.retry_max_tokens,
                        save_problems=args.save_problems,
                    )
                    for ep, sample in chunk
                ]
            else:
                with ThreadPoolExecutor(max_workers=parallel_batch_size) as executor:
                    futures = [
                        executor.submit(
                            _run_inference_sample,
                            ep=ep,
                            total=len(selected),
                            sample=sample,
                            provider=provider,
                            model=model,
                            system_prompt=system_prompt,
                            max_tokens=args.max_tokens,
                            retry_empty=args.retry_empty,
                            retry_max_tokens=args.retry_max_tokens,
                            save_problems=args.save_problems,
                        )
                        for ep, sample in chunk
                    ]
                    results = [future.result() for future in futures]

            for record, output_lines in results:
                if args.print_outputs:
                    for line in output_lines:
                        print(_clip_for_print(line, args.print_output_limit), flush=True)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(
                    f"ep {record['episode_id']:>3}/{len(selected)} "
                    f"pred={record['pred']!r} gold={record['gold']!r}",
                    flush=True,
                )

    eval_result = evaluate_inference_file(
        inference_path=inference_path,
        output_path=episodes_path,
        eval_method=active_eval_method,
        rule_math_equal=rule_math_equal,
        provider=provider,
        judge_model=judge_model,
        judge_max_tokens=args.judge_max_tokens,
        parallel_batch_size=parallel_batch_size,
        print_outputs=args.print_outputs,
        print_output_limit=args.print_output_limit,
    )
    summary = {
        "mode": "direct_inference",
        "eval_method": active_eval_method,
        "requested_eval_method": requested_eval_method,
        "task": args.task_name,
        "model": model,
        "judge_model": judge_model,
        "provider": os.getenv("LLM_PROVIDER", "openai"),
        "split": args.split,
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "local_dataset": local_dataset,
        "rule_eval_root": str(rule_root) if rule_root else None,
        "skills_dir": str(skills_dir) if skills_dir else None,
        "learned_skills": learned_names,
        "episodes": len(selected),
        "start_index": args.start_index,
        "parallel_batch_size": parallel_batch_size,
        "evaluated": eval_result["evaluated"],
        "correct": eval_result["correct"],
        "accuracy": eval_result["accuracy"],
        "seed": args.seed,
        "shuffle": args.shuffle,
        "duration_sec": round(time.time() - total_start, 3),
        "inference_path": str(inference_path),
        "episodes_path": str(episodes_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if eval_result["evaluated"]:
        print(
            f"accuracy={eval_result['accuracy']:.4f} "
            f"correct={eval_result['correct']}/{eval_result['evaluated']}"
        )
    else:
        print(f"inference_done={len(selected)} evaluation=skipped")
    print(f"summary={summary_path}")
    return summary


def _evaluate_record(
    *,
    record: dict[str, Any],
    eval_method: str,
    rule_math_equal: Any,
    provider: Any,
    judge_model: str,
    judge_max_tokens: int,
) -> tuple[dict[str, Any], list[str]]:
    pred = record.get("pred", "")
    gold = record.get("gold", "")
    problem = record.get("problem") or ""
    local_correct, local_match_method = _answers_equivalent(pred, gold)
    judge_error = ""
    judge_reason = ""
    judge_raw = ""
    rule_error = ""
    correct: bool | None = None
    score: float | None = None
    match_method = "not_evaluated"
    output_lines: list[str] = []

    if eval_method == "none":
        pass
    elif eval_method == "rule":
        try:
            correct = bool(rule_math_equal(pred, gold, timeout=True))
            score = 1.0 if correct else 0.0
            match_method = "omni_math_rule:math_equal"
            output_lines.extend(
                [
                    "--- Rule eval output ---",
                    f"prediction={pred!r}\nreference={gold!r}\nequivalent={correct}",
                ]
            )
        except Exception as exc:
            rule_error = str(exc)
            correct = False
            score = 0.0
            match_method = "omni_math_rule:error"
            output_lines.extend(["--- Rule eval error ---", rule_error])
    elif eval_method == "llm":
        try:
            correct, judge_reason, judge_raw = _judge_equivalent(
                provider,
                judge_model=judge_model,
                problem=problem,
                pred=pred,
                gold=gold,
                max_tokens=judge_max_tokens,
            )
            score = 1.0 if correct else 0.0
            match_method = f"judge:{judge_model}"
            output_lines.extend(["--- Judge output ---", f"[chars={len(judge_raw)}]", judge_raw])
        except Exception as exc:
            judge_error = str(exc)
            correct = False
            score = 0.0
            match_method = f"judge_error:{judge_model}"
            output_lines.extend(["--- Judge error ---", judge_error])
    else:
        correct = local_correct
        score = 1.0 if correct else 0.0
        match_method = local_match_method

    record.update(
        {
            "local_correct": local_correct,
            "local_match_method": local_match_method,
            "judge_model": judge_model if eval_method == "llm" else None,
            "judge_reason": judge_reason,
            "judge_raw": judge_raw,
            "judge_error": judge_error,
            "rule_error": rule_error,
            "correct": correct,
            "score": score,
            "match_method": match_method,
        }
    )
    return record, output_lines


def evaluate_inference_file(
    *,
    inference_path: Path,
    output_path: Path,
    eval_method: str,
    rule_math_equal: Any,
    provider: Any,
    judge_model: str,
    judge_max_tokens: int,
    parallel_batch_size: int,
    print_outputs: bool,
    print_output_limit: int,
) -> dict[str, Any]:
    correct_count = 0
    evaluated_count = 0

    records = [
        json.loads(line)
        for line in inference_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    parallel_batch_size = max(1, parallel_batch_size)
    with output_path.open("w", encoding="utf-8") as dst:
        for chunk in _iter_chunks(records, parallel_batch_size):
            if parallel_batch_size == 1:
                results = [
                    _evaluate_record(
                        record=record,
                        eval_method=eval_method,
                        rule_math_equal=rule_math_equal,
                        provider=provider,
                        judge_model=judge_model,
                        judge_max_tokens=judge_max_tokens,
                    )
                    for record in chunk
                ]
            else:
                with ThreadPoolExecutor(max_workers=parallel_batch_size) as executor:
                    futures = [
                        executor.submit(
                            _evaluate_record,
                            record=record,
                            eval_method=eval_method,
                            rule_math_equal=rule_math_equal,
                            provider=provider,
                            judge_model=judge_model,
                            judge_max_tokens=judge_max_tokens,
                        )
                        for record in chunk
                    ]
                    results = [future.result() for future in futures]

            for record, output_lines in results:
                if record.get("correct") is not None:
                    evaluated_count += 1
                    correct_count += int(bool(record["correct"]))
                if print_outputs:
                    for line in output_lines:
                        print(_clip_for_print(line, print_output_limit), flush=True)
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")

    accuracy = correct_count / evaluated_count if evaluated_count else None
    return {"evaluated": evaluated_count, "correct": correct_count, "accuracy": accuracy}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--parallel-batch-size",
        type=int,
        default=int(os.getenv("OMNI_MATH_PARALLEL_BATCH_SIZE", "1")),
        help="Number of Omni-MATH samples to infer/evaluate concurrently. 1 keeps sequential behavior.",
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--retry-empty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retry-max-tokens", type=int, default=12000)
    parser.add_argument("--judge-model", default=os.getenv("OMNI_MATH_JUDGE_MODEL", "minimax/minimax-m2.7"))
    parser.add_argument("--judge-max-tokens", type=int, default=2048)
    parser.add_argument("--eval-method", choices=["none", "rule", "llm", "local"], default=os.getenv("OMNI_MATH_EVAL_METHOD", "rule"))
    parser.add_argument("--rule-eval-root", type=Path, default=os.getenv("OMNI_MATH_RULE_ROOT") or None)
    parser.add_argument("--allow-missing-rule-eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--split", default=os.getenv("OMNI_MATH_SPLIT", DEFAULT_SPLIT))
    parser.add_argument("--task-name", default=os.getenv("OMNI_MATH_TASK_NAME", "omni_math"))
    parser.add_argument("--seed", type=int, default=int(os.getenv("OMNI_MATH_SEED", "0")))
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("OMNI_MATH_SHUFFLE", "1").strip().lower() not in {"0", "false", "no"},
    )
    parser.add_argument("--dataset", default=os.getenv("OMNI_MATH_DATASET", DEFAULT_DATASET))
    parser.add_argument("--dataset-config", default=os.getenv("OMNI_MATH_DATASET_CONFIG") or None)
    parser.add_argument("--local-dataset", default=os.getenv("OMNI_MATH_LOCAL_DATASET") or None)
    parser.add_argument("--save-problems", action="store_true")
    parser.add_argument(
        "--print-outputs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print each solver LLM output and judge output (default: true).",
    )
    parser.add_argument("--print-output-limit", type=int, default=6000)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
