"""Server-side state and service layer for the CorpDesk site."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from cwb.server.corpdesk.data_loader import (
    load_approvals_seed,
    load_inventory,
    load_incidents_seed,
    load_requests_seed,
)


DEFAULT_VIRTUAL_NOW_ISO = "2026-04-15T09:00:00"


def _format_datetime(value: datetime) -> str:
    return value.strftime("%b %d, %Y %I:%M %p")


def _deepcopy_list(records: list[dict]) -> list[dict]:
    return [deepcopy(record) for record in records]


def _normalize_request(record: dict) -> dict:
    normalized = deepcopy(record)
    normalized.setdefault("record_id", "REQ-0000")
    normalized.setdefault("record_type", "request")
    normalized.setdefault("title", "")
    normalized.setdefault("record_status", "submitted")
    normalized.setdefault("record_assignee_team", "")
    normalized.setdefault("linked_employee_id", None)
    normalized.setdefault("linked_asset_ids", [])
    normalized.setdefault("linked_ci_ids", [])
    normalized.setdefault("linked_service_id", None)
    normalized.setdefault("catalog_item_id", None)
    normalized.setdefault("catalog_config", {})
    normalized.setdefault("approval_status", "not_required")
    normalized.setdefault("approval_chain", [])
    normalized.setdefault("approval_ids", [])
    normalized.setdefault("cost_estimate", 0.0)
    normalized.setdefault("lead_time_days", 0)
    normalized.setdefault("reason_code", "")
    normalized.setdefault("resolution_code", "")
    normalized.setdefault("source_inventory_pool", None)
    normalized.setdefault("created_at_iso", DEFAULT_VIRTUAL_NOW_ISO)
    normalized.setdefault("source", "catalog")
    return normalized


def _normalize_incident(record: dict) -> dict:
    normalized = deepcopy(record)
    normalized.setdefault("record_id", "INC-0000")
    normalized.setdefault("record_type", "incident")
    normalized.setdefault("title", "")
    normalized.setdefault("description", "")
    normalized.setdefault("record_status", "new")
    normalized.setdefault("record_assignee_team", "Service Desk")
    normalized.setdefault("record_priority", "P3")
    normalized.setdefault("record_impact", "medium")
    normalized.setdefault("record_urgency", "medium")
    normalized.setdefault("linked_employee_id", None)
    normalized.setdefault("linked_asset_ids", [])
    normalized.setdefault("linked_ci_ids", [])
    normalized.setdefault("linked_service_id", None)
    normalized.setdefault("duplicate_of", None)
    normalized.setdefault("parent_record_id", None)
    normalized.setdefault("reason_code", "")
    normalized.setdefault("resolution_code", "")
    normalized.setdefault("created_at_iso", DEFAULT_VIRTUAL_NOW_ISO)
    return normalized


def _normalize_approval(record: dict) -> dict:
    normalized = deepcopy(record)
    normalized.setdefault("record_id", "APR-0000")
    normalized.setdefault("record_type", "approval")
    normalized.setdefault("title", "")
    normalized.setdefault("record_status", "pending")
    normalized.setdefault("approval_status", normalized["record_status"])
    normalized.setdefault("target_record_type", "request")
    normalized.setdefault("target_record_id", "")
    normalized.setdefault("required_role", "")
    normalized.setdefault("record_assignee_team", "")
    normalized.setdefault("reason_code", "")
    normalized.setdefault("created_at_iso", DEFAULT_VIRTUAL_NOW_ISO)
    return normalized


def _normalize_brief(record: dict) -> dict:
    normalized = deepcopy(record)
    brief_id = normalized.get("brief_id") or normalized.get("record_id") or "BRF-0000"
    normalized["brief_id"] = brief_id
    normalized.setdefault("record_id", brief_id)
    normalized.setdefault("record_type", "brief")
    normalized.setdefault("title", "")
    normalized.setdefault("summary", "")
    normalized.setdefault("status", "open")
    normalized.setdefault("completion_code", "")
    normalized.setdefault("detail_sections", [])
    normalized.setdefault("context_links", [])
    normalized.setdefault("target_record_ids", [])
    normalized.setdefault("created_at_iso", DEFAULT_VIRTUAL_NOW_ISO)
    normalized.setdefault("completed_at_iso", None)
    return normalized


def _inventory_pool_for_selection(
    inventory: list[dict],
    inventory_sku: str | None,
    location: str | None,
) -> dict | None:
    if not inventory_sku:
        return None
    preferred = next(
        (
            row for row in inventory
            if row.get("inventory_sku") == inventory_sku and row.get("location") == location
        ),
        None,
    )
    if preferred is not None:
        return preferred
    return next((row for row in inventory if row.get("inventory_sku") == inventory_sku), None)


def _find_option(field: dict, value: str | None) -> dict | None:
    if value is None:
        return None
    for option in field.get("options", []):
        if option.get("value") == value:
            return option
    return None


def _quote_for_catalog_item(
    catalog_item: dict,
    requester: dict,
    config: dict[str, Any],
    inventory: list[dict],
    *,
    assign_inventory_pool: bool = True,
) -> dict:
    cost_estimate = float(catalog_item.get("base_cost", 0))
    lead_time_days = int(catalog_item.get("base_lead_time_days", 0))
    source_inventory_pool = None

    for field in catalog_item.get("config_fields", []):
        selected_value = config.get(field["name"])
        if selected_value in (None, ""):
            selected_value = field.get("default")
            if selected_value is not None:
                config[field["name"]] = selected_value
        option = _find_option(field, selected_value)
        if option is None:
            continue
        cost_estimate += float(option.get("cost_delta", 0))
        lead_time_days = max(lead_time_days, int(option.get("lead_time_days", lead_time_days)))
        if not assign_inventory_pool:
            continue
        inventory_sku = option.get("inventory_sku")
        pool = _inventory_pool_for_selection(inventory, inventory_sku, requester.get("location"))
        if pool is not None:
            source_inventory_pool = pool["pool_id"]
            lead_time_days = min(lead_time_days, int(pool.get("lead_time_days", lead_time_days)))

    return {
        "cost_estimate": round(cost_estimate, 2),
        "lead_time_days": lead_time_days,
        "source_inventory_pool": source_inventory_pool,
    }


def _approval_chain_for_request(catalog_item: dict, requester: dict, quote: dict) -> list[str]:
    chain: list[str] = []
    final_cost = quote["cost_estimate"]

    manager_threshold = float(catalog_item.get("manager_approval_threshold", 0) or 0)
    director_threshold = float(catalog_item.get("director_approval_threshold", 0) or 0)
    if final_cost >= manager_threshold and manager_threshold > 0:
        chain.append("manager")
    if final_cost >= director_threshold and director_threshold > 0:
        if "manager" not in chain:
            chain.append("manager")
        chain.append("director")
    if catalog_item.get("security_review_required"):
        chain.append("security")
    if requester.get("employment_type") == "contractor" and catalog_item.get("contractor_requires_owner_review"):
        chain.append("service_owner")

    ordered_unique: list[str] = []
    for role in chain:
        if role not in ordered_unique:
            ordered_unique.append(role)
    return ordered_unique


@dataclass
class CorpDeskState:
    virtual_now_iso: str = DEFAULT_VIRTUAL_NOW_ISO
    requests: list[dict] = field(default_factory=list)
    incidents: list[dict] = field(default_factory=list)
    approvals: list[dict] = field(default_factory=list)
    inventory: list[dict] = field(default_factory=list)
    inventory_reservations: list[dict] = field(default_factory=list)
    briefs: list[dict] = field(default_factory=list)
    event_log: list[dict] = field(default_factory=list)
    last_event: dict | None = None
    _event_counter: int = 0

    def virtual_now_display(self) -> str:
        return _format_datetime(datetime.fromisoformat(self.virtual_now_iso))

    def reset(self, data_dir: Path) -> None:
        self.virtual_now_iso = DEFAULT_VIRTUAL_NOW_ISO
        self.requests = [_normalize_request(record) for record in _deepcopy_list(load_requests_seed(data_dir))]
        self.incidents = [_normalize_incident(record) for record in _deepcopy_list(load_incidents_seed(data_dir))]
        self.approvals = [_normalize_approval(record) for record in _deepcopy_list(load_approvals_seed(data_dir))]
        self.inventory = _deepcopy_list(load_inventory(data_dir))
        self.inventory_reservations = []
        self.briefs = []
        self.event_log = []
        self.last_event = None
        self._event_counter = 0

    def seed_state(self, payload: dict) -> None:
        if payload.get("virtual_now"):
            self.virtual_now_iso = payload["virtual_now"]

        seed_records = payload.get("seed_records", {})
        for record in seed_records.get("requests", []):
            self._upsert_record("request", _normalize_request(record))
        for record in seed_records.get("incidents", []):
            self._upsert_record("incident", _normalize_incident(record))
        for record in seed_records.get("approvals", []):
            self._upsert_record("approval", _normalize_approval(record))

        for record in payload.get("seed_approvals", []):
            self._upsert_record("approval", _normalize_approval(record))

        for row in payload.get("seed_inventory", []):
            self._upsert_inventory_row(row)

        for record in payload.get("seed_briefs", []):
            self._upsert_record("brief", _normalize_brief(record))

        for assignment in payload.get("seed_assignments", []):
            record_type = assignment.get("record_type")
            record_id = assignment.get("record_id")
            record = self._find_record(record_type, record_id)
            if record is not None and assignment.get("record_assignee_team"):
                record["record_assignee_team"] = assignment["record_assignee_team"]

        if payload.get("seed_inventory_reservations"):
            self.inventory_reservations = _deepcopy_list(payload["seed_inventory_reservations"])

        for event in payload.get("seed_events", []):
            self._append_seed_event(event)

    def create_request(
        self,
        requester: dict,
        catalog_item: dict,
        config: dict[str, Any],
        *,
        linked_asset_ids: list[str] | None = None,
        reason_code: str = "",
        source: str = "catalog",
        assign_inventory_pool: bool = True,
    ) -> dict:
        quote = _quote_for_catalog_item(
            catalog_item,
            requester,
            config,
            self.inventory,
            assign_inventory_pool=assign_inventory_pool,
        )
        approval_chain = _approval_chain_for_request(catalog_item, requester, quote)
        record_id = self._next_id("REQ", [record["record_id"] for record in self.requests])

        request_record = _normalize_request(
            {
                "record_id": record_id,
                "title": f"{catalog_item['name']} for {requester['name']}",
                "record_status": "pending_approval" if approval_chain else "submitted",
                "record_assignee_team": catalog_item.get("fulfiller_team", "Service Desk"),
                "linked_employee_id": requester["id"],
                "linked_asset_ids": linked_asset_ids or [],
                "linked_service_id": catalog_item.get("linked_service_id"),
                "catalog_item_id": catalog_item["id"],
                "catalog_config": deepcopy(config),
                "approval_status": "pending" if approval_chain else "not_required",
                "approval_chain": approval_chain,
                "cost_estimate": quote["cost_estimate"],
                "lead_time_days": quote["lead_time_days"],
                "reason_code": reason_code,
                "source_inventory_pool": quote["source_inventory_pool"],
                "created_at_iso": self.virtual_now_iso,
                "source": source,
            }
        )
        self.requests.append(request_record)

        created_ids = [record_id]
        approval_ids: list[str] = []
        for role in approval_chain:
            approval_id = self._next_id("APR", [record["record_id"] for record in self.approvals] + approval_ids)
            approval_record = _normalize_approval(
                {
                    "record_id": approval_id,
                    "title": f"{role.title()} approval for {record_id}",
                    "record_status": "pending",
                    "approval_status": "pending",
                    "target_record_type": "request",
                    "target_record_id": record_id,
                    "required_role": role,
                    "record_assignee_team": catalog_item.get("fulfiller_team", "Service Desk"),
                    "created_at_iso": self.virtual_now_iso,
                }
            )
            approval_ids.append(approval_id)
            created_ids.append(approval_id)
            self.approvals.append(approval_record)
        request_record["approval_ids"] = approval_ids

        if assign_inventory_pool and quote["source_inventory_pool"]:
            self._reserve_inventory_pool(quote["source_inventory_pool"], record_id)

        updated_fields = ["record_status", "approval_status"]
        if quote["source_inventory_pool"]:
            updated_fields.append("source_inventory_pool")

        self._record_event(
            event_type="create_request",
            module="Catalog",
            target_record_type="request",
            target_record_id=record_id,
            created_record_ids=created_ids,
            touched_record_ids=created_ids,
            updated_fields=updated_fields,
            payload_snapshot={
                "linked_employee_id": requester["id"],
                "catalog_item_id": catalog_item["id"],
                "catalog_config": deepcopy(config),
                "reason_code": reason_code,
                "source": source,
            },
            before_snapshot=None,
            after_snapshot={
                "request": deepcopy(request_record),
                "approvals": [
                    deepcopy(record)
                    for record in self.approvals
                    if record["record_id"] in approval_ids
                ],
            },
        )
        return request_record

    def update_request(self, record_id: str, updates: dict[str, Any]) -> dict | None:
        record = self._find_record("request", record_id)
        if record is None:
            return None

        before = deepcopy(record)
        changed_fields = self._apply_updates(record, updates)
        if "source_inventory_pool" in changed_fields and record.get("source_inventory_pool"):
            self._sync_inventory_reservation(record)
        if not changed_fields:
            changed_fields = ["record_id"]

        self._record_event(
            event_type="update_request",
            module="Requests",
            target_record_type="request",
            target_record_id=record_id,
            touched_record_ids=[record_id],
            updated_fields=changed_fields,
            payload_snapshot=deepcopy(updates),
            before_snapshot=before,
            after_snapshot=deepcopy(record),
        )
        return record

    def update_incident(self, record_id: str, updates: dict[str, Any]) -> dict | None:
        record = self._find_record("incident", record_id)
        if record is None:
            return None

        before = deepcopy(record)
        changed_fields = self._apply_updates(record, updates)
        if not changed_fields:
            changed_fields = ["record_id"]

        self._record_event(
            event_type="update_incident",
            module="Incidents",
            target_record_type="incident",
            target_record_id=record_id,
            touched_record_ids=[record_id],
            updated_fields=changed_fields,
            payload_snapshot=deepcopy(updates),
            before_snapshot=before,
            after_snapshot=deepcopy(record),
        )
        return record

    def review_approval(self, record_id: str, decision: str, reason_code: str = "") -> dict | None:
        approval = self._find_record("approval", record_id)
        if approval is None:
            return None

        before = {
            "approval": deepcopy(approval),
            "request": None,
        }
        status = "approved" if decision == "approve" else "rejected"
        approval["approval_status"] = status
        approval["record_status"] = status
        approval["reason_code"] = reason_code

        target_request = self._find_record("request", approval.get("target_record_id"))
        if target_request is not None:
            before["request"] = deepcopy(target_request)
            sibling_approvals = [
                record
                for record in self.approvals
                if record.get("target_record_id") == target_request["record_id"]
            ]
            statuses = {record["approval_status"] for record in sibling_approvals}
            if "rejected" in statuses:
                target_request["approval_status"] = "rejected"
                target_request["record_status"] = "rejected"
            elif statuses == {"approved"}:
                target_request["approval_status"] = "approved"
                if target_request.get("record_status") == "pending_approval":
                    target_request["record_status"] = "approved"
            else:
                target_request["approval_status"] = "pending"

        touched_ids = [record_id]
        if target_request is not None:
            touched_ids.append(target_request["record_id"])

        self._record_event(
            event_type="review_approval",
            module="Approvals",
            target_record_type="approval",
            target_record_id=record_id,
            touched_record_ids=touched_ids,
            updated_fields=["approval_status", "record_status", "reason_code"],
            payload_snapshot={"decision": decision, "reason_code": reason_code},
            before_snapshot=before,
            after_snapshot={
                "approval": deepcopy(approval),
                "request": deepcopy(target_request) if target_request else None,
            },
        )
        return approval

    def create_replacement_request(
        self,
        asset: dict,
        requester: dict,
        catalog_item: dict,
        config: dict[str, Any],
        *,
        reason_code: str = "warranty_replacement",
    ) -> dict:
        return self.create_request(
            requester=requester,
            catalog_item=catalog_item,
            config=config,
            linked_asset_ids=[asset["id"]],
            reason_code=reason_code,
            source="asset",
            assign_inventory_pool=False,
        )

    def complete_brief(self, brief_id: str, completion_code: str = "") -> dict | None:
        brief = self._find_record("brief", brief_id)
        if brief is None:
            return None

        before = deepcopy(brief)
        changed_fields: list[str] = []
        if brief.get("status") != "completed":
            brief["status"] = "completed"
            changed_fields.append("status")
        if completion_code and brief.get("completion_code") != completion_code:
            brief["completion_code"] = completion_code
            changed_fields.append("completion_code")
        if brief.get("completed_at_iso") != self.virtual_now_iso:
            brief["completed_at_iso"] = self.virtual_now_iso
            changed_fields.append("completed_at_iso")
        if not changed_fields:
            changed_fields = ["record_id"]

        self._record_event(
            event_type="complete_brief",
            module="Assignments",
            target_record_type="brief",
            target_record_id=brief_id,
            touched_record_ids=[brief_id],
            updated_fields=changed_fields,
            payload_snapshot={"completion_code": completion_code},
            before_snapshot=before,
            after_snapshot=deepcopy(brief),
        )
        return brief

    def submit_for_review(self, payload: dict | None = None) -> dict:
        payload = payload or {}
        touched_ids = sorted(
            {
                record_id
                for event in self.event_log
                for record_id in event.get("touched_record_ids", [])
            }
        )
        submission_payload = {
            "submission_status": payload.get("submission_status", "complete"),
            "touched_record_ids": touched_ids,
            **{key: value for key, value in payload.items() if key != "submission_status"},
        }
        event = self._record_event(
            event_type="finish_task",
            module="Review",
            target_record_type=None,
            target_record_id=None,
            touched_record_ids=touched_ids,
            updated_fields=[],
            payload_snapshot=submission_payload,
            before_snapshot=None,
            after_snapshot=None,
        )
        return event

    def to_dict(self) -> dict:
        return {
            "virtual_now": self.virtual_now_iso,
            "requests": self.requests,
            "incidents": self.incidents,
            "approvals": self.approvals,
            "inventory": self.inventory,
            "inventory_reservations": self.inventory_reservations,
            "briefs": self.briefs,
            "event_log": self.event_log,
            "last_event": self.last_event,
            "action_log": [
                {
                    "action_type": event.get("event_type"),
                    "record_type": event.get("target_record_type"),
                    "record_id": event.get("target_record_id"),
                }
                for event in self.event_log
                if event.get("target_record_type") and event.get("target_record_id")
            ],
            "last_action": (
                {
                    "action_type": self.last_event.get("event_type"),
                    "record_type": self.last_event.get("target_record_type"),
                    "record_id": self.last_event.get("target_record_id"),
                }
                if self.last_event and self.last_event.get("target_record_type") and self.last_event.get("target_record_id")
                else None
            ),
        }

    def _append_seed_event(self, event: dict) -> None:
        incoming = deepcopy(event)
        if "event_id" not in incoming:
            self._event_counter += 1
            incoming["event_id"] = f"EVT-{self._event_counter:04d}"
        incoming.setdefault("event_type", "seed_event")
        incoming.setdefault("module", "Seed")
        incoming.setdefault("created_record_ids", [])
        incoming.setdefault("touched_record_ids", [])
        incoming.setdefault("updated_fields", [])
        incoming.setdefault("payload_snapshot", {})
        incoming.setdefault("before_snapshot", None)
        incoming.setdefault("after_snapshot", None)
        incoming.setdefault("virtual_timestamp", self.virtual_now_iso)
        self.event_log.append(incoming)
        self.last_event = incoming

    def _apply_updates(self, record: dict, updates: dict[str, Any]) -> list[str]:
        changed_fields: list[str] = []
        for key, value in updates.items():
            if value is None:
                continue
            if isinstance(value, str) and value == "":
                continue
            if record.get(key) != value:
                record[key] = value
                changed_fields.append(key)
        return changed_fields

    def _sync_inventory_reservation(self, request_record: dict) -> None:
        record_id = request_record["record_id"]
        pool_id = request_record.get("source_inventory_pool")
        existing = next(
            (row for row in self.inventory_reservations if row.get("record_id") == record_id),
            None,
        )
        if existing and existing.get("pool_id") == pool_id:
            return
        if existing:
            old_pool = next((row for row in self.inventory if row.get("pool_id") == existing.get("pool_id")), None)
            if old_pool is not None:
                old_pool["available_quantity"] = int(old_pool.get("available_quantity", 0)) + 1
            self.inventory_reservations = [
                row for row in self.inventory_reservations
                if row.get("record_id") != record_id
            ]
        if pool_id:
            self._reserve_inventory_pool(pool_id, record_id)

    def _reserve_inventory_pool(self, pool_id: str, record_id: str) -> None:
        pool = next((row for row in self.inventory if row["pool_id"] == pool_id), None)
        if pool is None:
            return
        existing = next(
            (row for row in self.inventory_reservations if row.get("record_id") == record_id),
            None,
        )
        if existing is not None:
            return
        if int(pool.get("available_quantity", 0)) <= 0:
            return
        pool["available_quantity"] = int(pool["available_quantity"]) - 1
        self.inventory_reservations.append({"pool_id": pool_id, "record_id": record_id})

    def _upsert_record(self, record_type: str, record: dict) -> None:
        bucket = self._record_bucket(record_type)
        existing = next((entry for entry in bucket if entry["record_id"] == record["record_id"]), None)
        if existing is None:
            bucket.append(record)
        else:
            existing.update(record)

    def _upsert_inventory_row(self, row: dict) -> None:
        existing = next((entry for entry in self.inventory if entry["pool_id"] == row["pool_id"]), None)
        if existing is None:
            self.inventory.append(deepcopy(row))
        else:
            existing.update(deepcopy(row))

    def _record_bucket(self, record_type: str) -> list[dict]:
        if record_type == "request":
            return self.requests
        if record_type == "incident":
            return self.incidents
        if record_type == "approval":
            return self.approvals
        if record_type == "brief":
            return self.briefs
        raise ValueError(f"Unknown CorpDesk record type: {record_type}")

    def _find_record(self, record_type: str | None, record_id: str | None) -> dict | None:
        if not record_type or not record_id:
            return None
        bucket = self._record_bucket(record_type)
        return next((record for record in bucket if record["record_id"] == record_id), None)

    def _next_id(self, prefix: str, existing_ids: list[str]) -> str:
        max_seen = 0
        for value in existing_ids:
            if not value.startswith(prefix):
                continue
            try:
                max_seen = max(max_seen, int(value.split("-")[-1]))
            except ValueError:
                continue
        return f"{prefix}-{max_seen + 1:04d}"

    def _next_event_id(self) -> str:
        self._event_counter += 1
        return f"EVT-{self._event_counter:04d}"

    def _record_event(
        self,
        *,
        event_type: str,
        module: str,
        target_record_type: str | None,
        target_record_id: str | None,
        created_record_ids: list[str] | None = None,
        touched_record_ids: list[str] | None = None,
        updated_fields: list[str] | None = None,
        payload_snapshot: dict | None = None,
        before_snapshot: Any = None,
        after_snapshot: Any = None,
    ) -> dict:
        event = {
            "event_id": self._next_event_id(),
            "event_type": event_type,
            "module": module,
            "target_record_type": target_record_type,
            "target_record_id": target_record_id,
            "created_record_ids": deepcopy(created_record_ids or []),
            "touched_record_ids": deepcopy(touched_record_ids or []),
            "updated_fields": deepcopy(updated_fields or []),
            "payload_snapshot": deepcopy(payload_snapshot or {}),
            "before_snapshot": deepcopy(before_snapshot),
            "after_snapshot": deepcopy(after_snapshot),
            "virtual_timestamp": self.virtual_now_iso,
        }
        self.event_log.append(event)
        self.last_event = event
        return event


_state = CorpDeskState()


def get_state() -> CorpDeskState:
    return _state
