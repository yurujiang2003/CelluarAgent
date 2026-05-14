"""Workflow integration tests for CorpDesk state mutations."""

from __future__ import annotations

from cwb.server.internal_api import internal_api_headers
from cwb.server.corpdesk.ui_registry import ui_id_for_token


def test_catalog_request_creates_structured_request_and_review_chain(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.post(
        "/corpdesk/catalog/figma-access/request",
        data={
            "requester_employee_id": "113",
            "access_level": "viewer",
            "duration_days": "90",
            "reason_code": ui_id_for_token("request_reason_code", "vendor_collaboration"),
        },
    )

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()
    record = state["requests"][-1]

    assert record["linked_employee_id"] == 113
    assert record["catalog_item_id"] == "CAT-FIGMA"
    assert record["catalog_config"] == {"access_level": "viewer", "duration_days": "90"}
    assert record["approval_status"] == "pending"
    assert record["approval_chain"] == ["service_owner"]
    assert record["record_status"] == "pending_approval"
    assert state["event_log"][-1]["event_type"] == "create_request"


def test_incident_workbench_persists_service_ci_and_duplicate_links(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.post(
        "/corpdesk/incidents/INC-7001/workbench",
        data={
            "record_status": ui_id_for_token("incident_status", "triaged"),
            "record_assignee_team": "Finance Systems",
            "record_priority": "P1",
            "record_impact": "critical",
            "record_urgency": "critical",
            "linked_service_id": "SVC-PAYROLL",
            "linked_ci_ids": ["CI-PAYROLL-WEB"],
            "duplicate_of": "INC-6991",
            "parent_record_id": "INC-6991",
            "reason_code": ui_id_for_token("incident_reason_code", "major_incident"),
            "resolution_code": "",
        },
    )

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()
    incident = next(record for record in state["incidents"] if record["record_id"] == "INC-7001")

    assert incident["record_status"] == "triaged"
    assert incident["record_assignee_team"] == "Finance Systems"
    assert incident["record_priority"] == "P1"
    assert incident["linked_service_id"] == "SVC-PAYROLL"
    assert incident["linked_ci_ids"] == ["CI-PAYROLL-WEB"]
    assert incident["duplicate_of"] == "INC-6991"
    assert incident["parent_record_id"] == "INC-6991"
    assert state["event_log"][-1]["event_type"] == "update_incident"


def test_approval_workbench_updates_target_request_state(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.post(
        "/corpdesk/approvals/APR-6001/workbench",
        data={
            "decision": ui_id_for_token("approval_decision", "reject"),
            "reason_code": ui_id_for_token("approval_reason_code", "invalid_role_or_plan"),
        },
    )

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()
    approval = next(record for record in state["approvals"] if record["record_id"] == "APR-6001")
    request = next(record for record in state["requests"] if record["record_id"] == "REQ-5001")

    assert approval["approval_status"] == "rejected"
    assert approval["reason_code"] == "invalid_role_or_plan"
    assert request["approval_status"] == "rejected"
    assert request["record_status"] == "rejected"
    assert state["event_log"][-1]["event_type"] == "review_approval"


def test_asset_replacement_workbench_creates_linked_request(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.post(
        "/corpdesk/assets/AST-LAP-3001/replacement",
        data={
            "model": "lenovo-14",
            "reason_code": ui_id_for_token("request_reason_code", "warranty_replacement"),
        },
    )

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()
    request = state["requests"][-1]

    assert request["catalog_item_id"] == "CAT-LAP-REPL"
    assert request["linked_employee_id"] == 119
    assert request["linked_asset_ids"] == ["AST-LAP-3001"]
    assert request["catalog_config"] == {"model": "lenovo-14"}
    assert request["reason_code"] == "warranty_replacement"
    assert request["source"] == "asset"
    assert request["source_inventory_pool"] is None
    assert state["inventory_reservations"] == []
    assert state["event_log"][-1]["event_type"] == "create_request"


def test_asset_replacement_workbench_rejects_missing_or_invalid_model(client):
    client.post("/api/reset?envs=corpdesk")
    initial_state = client.get("/api/corpdesk/state").get_json()
    initial_request_count = len(initial_state["requests"])

    missing_model = client.post(
        "/corpdesk/assets/AST-LAP-3001/replacement",
        data={"reason_code": ui_id_for_token("request_reason_code", "warranty_replacement")},
    )

    assert missing_model.status_code == 400
    assert "Select a value for Replacement model." in missing_model.get_data(as_text=True)

    invalid_model = client.post(
        "/corpdesk/assets/AST-LAP-3001/replacement",
        data={
            "model": "not-a-real-model",
            "reason_code": ui_id_for_token("request_reason_code", "warranty_replacement"),
        },
    )

    assert invalid_model.status_code == 400
    assert "must use one of the available options" in invalid_model.get_data(as_text=True)

    state = client.get("/api/corpdesk/state").get_json()
    assert len(state["requests"]) == initial_request_count


def test_request_workbench_is_the_only_inventory_reservation_path(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.post(
        "/corpdesk/requests/REQ-5101/workbench",
        data={
            "record_status": ui_id_for_token("request_status", "fulfilled"),
            "record_assignee_team": "Workplace Engineering",
            "reason_code": "",
            "resolution_code": ui_id_for_token("request_resolution_code", "fulfilled_from_stock"),
            "source_inventory_pool": "POOL-LAP-LEN14-BER",
        },
    )

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()
    request = next(record for record in state["requests"] if record["record_id"] == "REQ-5101")

    assert request["source_inventory_pool"] == "POOL-LAP-LEN14-BER"
    assert state["inventory_reservations"] == [{"pool_id": "POOL-LAP-LEN14-BER", "record_id": "REQ-5101"}]


def test_submit_for_review_records_finish_event(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.post("/corpdesk/submit-review", data={"submission_status": "complete"})

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()

    assert state["event_log"][-1]["event_type"] == "finish_task"
    assert state["event_log"][-1]["payload_snapshot"]["submission_status"] == "complete"


def test_assignment_completion_records_business_label_mapping(client):
    client.post("/api/reset?envs=corpdesk")
    client.post(
        "/api/corpdesk/seed_state",
        headers=internal_api_headers(),
        json={
            "seed_briefs": [
                {
                    "brief_id": "BRF-TEST-1",
                    "record_id": "BRF-TEST-1",
                    "record_type": "brief",
                    "title": "Check assignment flow",
                    "summary": "Smoke test",
                    "status": "open",
                    "completion_code": "",
                    "detail_sections": [{"heading": "Details", "paragraphs": ["Close this assignment."], "bullets": []}],
                    "context_links": [],
                    "target_record_ids": [],
                    "created_at_iso": "2026-04-15T09:00:00",
                    "completed_at_iso": None,
                }
            ]
        },
    )

    response = client.post(
        "/corpdesk/assignments/BRF-TEST-1/complete",
        data={"completion_code": ui_id_for_token("brief_completion_code", "handled")},
    )

    assert response.status_code == 302

    state = client.get("/api/corpdesk/state").get_json()
    brief = next(record for record in state["briefs"] if record["record_id"] == "BRF-TEST-1")

    assert brief["status"] == "completed"
    assert brief["completion_code"] == "handled"
    assert state["event_log"][-1]["event_type"] == "complete_brief"
