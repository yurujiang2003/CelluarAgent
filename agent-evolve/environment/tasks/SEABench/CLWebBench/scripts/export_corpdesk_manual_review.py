#!/usr/bin/env python3
"""Export CorpDesk tasks into a compact Markdown table for manual review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "tasks" / "corpdesk_tasks.yaml"
DEFAULT_OUTPUT = ROOT / "data" / "tasks" / "corpdesk_manual_review.md"


def _task_numeric_suffix(task_id: str) -> int:
    return int(task_id.rsplit("_", 1)[-1])


def _compact_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _check_to_text(check: dict[str, Any]) -> str:
    field = check["field"]
    op = check["operator"]
    value = check.get("value")

    if op == "==":
        return f"{field}={_compact_value(value)}"
    if op == "!=":
        return f"{field}!={_compact_value(value)}"
    if op == "contains":
        return f"{field} contains {_compact_value(value)}"
    if op == "contains_all":
        return f"{field} contains all {_compact_value(value)}"
    if op == "all_in":
        return f"{field} only in {_compact_value(value)}"
    if op == "collection_equals":
        return f"{field} exactly {_compact_value(value)}"
    if op == "length_equals":
        return f"{field} length={_compact_value(value)}"
    if op == "matches_record_id":
        selector = check.get("selector", {})
        label = selector.get("record_id") or selector.get("match_initial", {}).get("title") or selector.get("record_type")
        return f"{field} matches {label}"
    if op == ">=":
        return f"{field}>={_compact_value(value)}"
    if op == "<=":
        return f"{field}<={_compact_value(value)}"
    if op == "exists":
        return f"{field} exists"
    if op == "not_exists":
        return f"{field} absent"
    if op == "in":
        return f"{field} in {_compact_value(value)}"
    if op == "is_true":
        return f"{field}=True"
    if op == "is_false":
        return f"{field}=False"
    return f"{field} {op} {_compact_value(value)}"


def _summarize_created_record_set(cfg: dict[str, Any]) -> str:
    pieces: list[str] = []
    for expected in cfg.get("expected_creates", []):
        matcher = expected.get("matcher", {})
        payload = matcher.get("payload_contains", {})
        payload_bits = [f"{field}={_compact_value(value)}" for field, value in payload.items()]
        check_bits = [_check_to_text(check) for check in expected.get("checks", [])]
        pieces.append("create: " + ", ".join(payload_bits + check_bits))
    if cfg.get("forbid_extra_creates"):
        pieces.append("no extra creates")
    return "; ".join(pieces)


def _summarize_mutation_events(cfg: dict[str, Any]) -> str:
    pieces = []
    for matcher in cfg.get("required", []):
        event_type = matcher.get("event_type", "mutation")
        target = matcher.get("target_record_id") or matcher.get("target_record_type") or "target"
        count = matcher.get("count")
        label = f"{event_type} -> {target}"
        if count is not None:
            label += f" x{count}"
        pieces.append(label)
    return "; ".join(pieces)


def _summarize_record_set_state(cfg: dict[str, Any]) -> str:
    pieces = []
    for record in cfg.get("records", []):
        selector = record.get("selector", {})
        target = selector.get("record_id") or selector.get("record_type") or "record"
        checks = ", ".join(_check_to_text(check) for check in record.get("checks", []))
        pieces.append(f"{target}: {checks}")
    return "; ".join(pieces)


def _summarize_consistency(cfg: dict[str, Any]) -> str:
    pieces = []
    for rule in cfg.get("rules", []):
        selector = rule.get("selector", {})
        target = selector.get("record_id") or selector.get("record_type") or "record"
        pieces.append(f"{rule.get('rule')} on {target}")
    return "; ".join(pieces)


def _summarize_scope(cfg: dict[str, Any]) -> str:
    event_types = ",".join(cfg.get("event_types", []))
    allowed = ",".join(cfg.get("allowed_record_ids", []))
    return f"{event_types}: only {allowed}" if event_types or allowed else "restricted scope"


def _selector_label(selector: dict[str, Any]) -> str:
    if selector.get("record_id"):
        return str(selector["record_id"])
    match = selector.get("match_initial", {})
    return str(match.get("title") or match.get("summary") or selector.get("record_type") or "semantic target")


def _summarize_no_extra(cfg: dict[str, Any]) -> str:
    events = ",".join(cfg.get("allowed_event_types", [])) or "none"
    targets = ", ".join(_selector_label(selector) for selector in cfg.get("allowed_selectors", []))
    locked = sum(len(lock.get("fields", {})) for lock in cfg.get("locked_fields", []))
    pieces = [f"no extra work outside {events}"]
    if targets:
        pieces.append(f"semantic targets: {targets}")
    if locked:
        pieces.append(f"preserve {locked} locked field(s)")
    return "; ".join(pieces)


def _summarize_forbidden(cfg: dict[str, Any]) -> str:
    items = [matcher.get("event_type", "mutation") for matcher in cfg.get("forbidden", [])]
    return "forbid: " + ", ".join(items)


def _summarize_brief_state(cfg: dict[str, Any]) -> str:
    checks = ", ".join(_check_to_text(check) for check in cfg.get("checks", []))
    return f"brief: {checks}"


def summarize_evaluator(cfg: dict[str, Any]) -> str:
    evaluator_name = cfg["evaluator"]
    if evaluator_name == "FinishEventEvaluator":
        return "finish task"
    if evaluator_name == "BriefStateEvaluator":
        return _summarize_brief_state(cfg)
    if evaluator_name == "NoMutationEvaluator":
        return "no business mutations"
    if evaluator_name == "MutationEventEvaluator":
        return _summarize_mutation_events(cfg)
    if evaluator_name == "CreatedRecordSetEvaluator":
        return _summarize_created_record_set(cfg)
    if evaluator_name in {"RecordSetStateEvaluator", "RelatedRecordEvaluator"}:
        return _summarize_record_set_state(cfg)
    if evaluator_name == "ConsistencyEvaluator":
        return _summarize_consistency(cfg)
    if evaluator_name == "TouchedRecordScopeEvaluator":
        return _summarize_scope(cfg)
    if evaluator_name == "NoExtraWorkEvaluator":
        return _summarize_no_extra(cfg)
    if evaluator_name == "ForbiddenMutationEvaluator":
        return _summarize_forbidden(cfg)
    return evaluator_name


def _extract_requirements(audit: dict[str, Any]) -> str:
    texts: list[str] = []
    for item in audit.get("explicit_requirements", []):
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        else:
            text = str(item).strip()
        if text:
            texts.append(text)
    return " / ".join(texts)


def build_manual_review_row(raw_task: dict[str, Any], index: int) -> dict[str, str]:
    audit = raw_task["_audit"]
    instruction = _extract_requirements(audit) or raw_task["instruction"]
    check_points = " <br> ".join(summarize_evaluator(cfg) for cfg in raw_task.get("eval", []))
    return {
        "序号": str(index),
        # "可行性": audit["feasibility"],
        "任务描述": instruction,
        "Check点": check_points,
        # "角色": audit["task_role"],
        # "子类": audit["subfamily"],
    }


def select_tasks(raw_tasks: list[dict[str, Any]], start_id: int | None, end_id: int | None, role: str | None) -> list[dict[str, Any]]:
    selected = list(raw_tasks)
    if start_id is not None:
        selected = [task for task in selected if _task_numeric_suffix(task["task_id"]) >= start_id]
    if end_id is not None:
        selected = [task for task in selected if _task_numeric_suffix(task["task_id"]) <= end_id]
    if role is not None:
        selected = [task for task in selected if task["_audit"]["task_role"] == role]
    return selected


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_markdown(rows: list[dict[str, str]]) -> str:
    columns = ["序号", "任务描述", "Check点"]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_escape_md(row[column]) for column in columns) + " |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export CorpDesk tasks into a compact manual-review Markdown table.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--role", default=None, help="Optional exact task_role filter.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_tasks = yaml.safe_load(args.input.read_text(encoding="utf-8"))
    selected = select_tasks(raw_tasks, args.start_id, args.end_id, args.role)
    if not selected:
        raise SystemExit("No tasks matched the requested filters.")

    rows = [build_manual_review_row(task, index) for index, task in enumerate(selected, start=1)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(rows), encoding="utf-8")

    print(f"Wrote {len(rows)} manual-review rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
