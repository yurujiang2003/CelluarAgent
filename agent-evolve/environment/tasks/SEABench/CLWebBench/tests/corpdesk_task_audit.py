"""Shared helpers for CorpDesk v2 task audit tests."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import yaml

from cwb.evaluation.corpdesk import canonicalize_corpdesk_check, evaluate_corpdesk
from cwb.server.corpdesk.state import DEFAULT_VIRTUAL_NOW_ISO
from cwb.tasks.registry import TaskRegistry


ROOT_DIR = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT_DIR / "data" / "tasks" / "corpdesk_tasks.yaml"
CORPDESK_DATA_DIR = ROOT_DIR / "data" / "corpdesk"

RAW_TASKS = yaml.safe_load(TASKS_PATH.read_text(encoding="utf-8")) if TASKS_PATH.exists() else []
RAW_TASKS_BY_ID = {task["task_id"]: task for task in RAW_TASKS}
TASK_REGISTRY = TaskRegistry()

REQUESTS_SEED = json.loads((CORPDESK_DATA_DIR / "requests_seed.json").read_text(encoding="utf-8"))
INCIDENTS_SEED = json.loads((CORPDESK_DATA_DIR / "incidents_seed.json").read_text(encoding="utf-8"))
APPROVALS_SEED = json.loads((CORPDESK_DATA_DIR / "approvals_seed.json").read_text(encoding="utf-8"))
INVENTORY_SEED = json.loads((CORPDESK_DATA_DIR / "inventory.json").read_text(encoding="utf-8"))


def canonicalize_check(check: dict) -> tuple[str, str]:
    return canonicalize_corpdesk_check(check)


def _base_state() -> dict:
    return {
        "virtual_now": DEFAULT_VIRTUAL_NOW_ISO,
        "requests": deepcopy(REQUESTS_SEED),
        "incidents": deepcopy(INCIDENTS_SEED),
        "approvals": deepcopy(APPROVALS_SEED),
        "inventory": deepcopy(INVENTORY_SEED),
        "inventory_reservations": [],
        "briefs": [],
        "event_log": [],
        "last_event": None,
        "action_log": [],
        "last_action": None,
    }


def _record_bucket(state: dict, record_type: str) -> list[dict]:
    if record_type == "request":
        return state["requests"]
    if record_type == "incident":
        return state["incidents"]
    if record_type == "approval":
        return state["approvals"]
    if record_type == "brief":
        return state["briefs"]
    raise ValueError(f"Unknown CorpDesk record type: {record_type}")


def _merge_records(state: dict, record_type: str, records: list[dict]) -> None:
    bucket = _record_bucket(state, record_type)
    for record in records:
        record_id = record["record_id"]
        existing = next((entry for entry in bucket if entry["record_id"] == record_id), None)
        if existing is None:
            bucket.append(deepcopy(record))
        else:
            existing.update(deepcopy(record))


def _merge_inventory_rows(state: dict, rows: list[dict]) -> None:
    for row in rows:
        existing = next((entry for entry in state["inventory"] if entry["pool_id"] == row["pool_id"]), None)
        if existing is None:
            state["inventory"].append(deepcopy(row))
        else:
            existing.update(deepcopy(row))


def _apply_setup_config(state: dict, setup_config: dict) -> None:
    if setup_config.get("virtual_now"):
        state["virtual_now"] = setup_config["virtual_now"]

    seed_records = setup_config.get("seed_records", {})
    _merge_records(state, "request", seed_records.get("requests", []))
    _merge_records(state, "incident", seed_records.get("incidents", []))
    _merge_records(state, "approval", seed_records.get("approvals", []))
    _merge_records(state, "approval", setup_config.get("seed_approvals", []))
    _merge_records(state, "brief", setup_config.get("seed_briefs", []))
    _merge_inventory_rows(state, setup_config.get("seed_inventory", []))

    for assignment in setup_config.get("seed_assignments", []):
        record_type = assignment.get("record_type")
        record_id = assignment.get("record_id")
        if not record_type or not record_id:
            continue
        bucket = _record_bucket(state, record_type)
        existing = next((entry for entry in bucket if entry["record_id"] == record_id), None)
        if existing is not None and assignment.get("record_assignee_team"):
            existing["record_assignee_team"] = assignment["record_assignee_team"]

    if setup_config.get("seed_inventory_reservations"):
        state["inventory_reservations"] = deepcopy(setup_config["seed_inventory_reservations"])

    if setup_config.get("seed_events"):
        state["event_log"] = _normalize_event_log(setup_config["seed_events"], state["virtual_now"])


def _normalize_event_log(events: list[dict], virtual_now: str) -> list[dict]:
    normalized = []
    for index, event in enumerate(events, start=1):
        row = deepcopy(event)
        row.setdefault("event_id", f"EVT-{9000 + index:04d}")
        row.setdefault("module", "Seed")
        row.setdefault("event_type", "seed_event")
        row.setdefault("target_record_type", None)
        row.setdefault("target_record_id", None)
        row.setdefault("created_record_ids", [])
        row.setdefault("touched_record_ids", [])
        row.setdefault("updated_fields", [])
        row.setdefault("payload_snapshot", {})
        row.setdefault("before_snapshot", None)
        row.setdefault("after_snapshot", None)
        row.setdefault("virtual_timestamp", virtual_now)
        normalized.append(row)
    return normalized


def _derive_action_log(state: dict) -> None:
    state["last_event"] = state["event_log"][-1] if state["event_log"] else None
    state["action_log"] = [
        {
            "action_type": event.get("event_type"),
            "record_type": event.get("target_record_type"),
            "record_id": event.get("target_record_id"),
        }
        for event in state["event_log"]
        if event.get("target_record_type") and event.get("target_record_id")
    ]
    state["last_action"] = state["action_log"][-1] if state["action_log"] else None


def build_server_state(task_id: str, example: dict) -> dict:
    task = TASK_REGISTRY.get(task_id)
    state = _base_state()

    _apply_setup_config(state, task.setup_config)
    _apply_setup_config(state, example.get("setup_config", {}))

    if "requests" in example:
        _merge_records(state, "request", example["requests"])
    if "incidents" in example:
        _merge_records(state, "incident", example["incidents"])
    if "approvals" in example:
        _merge_records(state, "approval", example["approvals"])
    if "inventory" in example:
        _merge_inventory_rows(state, example["inventory"])
    if "inventory_reservations" in example:
        state["inventory_reservations"] = deepcopy(example["inventory_reservations"])
    if "briefs" in example:
        _merge_records(state, "brief", example["briefs"])
    if "virtual_now" in example:
        state["virtual_now"] = example["virtual_now"]

    if "event_log" in example:
        state["event_log"] = _normalize_event_log(example["event_log"], state["virtual_now"])

    _derive_action_log(state)
    return state


def evaluate_example(task_id: str, example: dict):
    task = TASK_REGISTRY.get(task_id)
    return evaluate_corpdesk(task, build_server_state(task_id, example))
