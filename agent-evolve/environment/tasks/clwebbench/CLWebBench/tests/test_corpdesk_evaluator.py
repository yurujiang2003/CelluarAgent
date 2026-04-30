"""Regression tests for CorpDesk evaluator terminal semantics."""

from __future__ import annotations

from copy import deepcopy

from cwb.evaluation.corpdesk import evaluate_corpdesk
from cwb.tasks.registry import TaskRegistry
from scripts.generate_corpdesk_v2 import _approved_request, _request_checks
from tests.corpdesk_task_audit import RAW_TASKS_BY_ID, build_server_state


def test_task_stays_open_before_review_submission():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_001")

    result = evaluate_corpdesk(task, build_server_state(task.task_id, {}))

    assert result.correct is False
    assert result.terminal is False
    assert result.details == "Awaiting review submission"


def test_wrong_finished_submission_fails_terminally():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_001")
    invalid_example = RAW_TASKS_BY_ID["corpdesk_v1_001"]["_audit"]["invalid_examples"][0]

    result = evaluate_corpdesk(task, build_server_state(task.task_id, invalid_example))

    assert result.correct is False
    assert result.terminal is True
    assert "catalog_config" in result.details


def test_multiple_review_submissions_fail():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_011")
    example = {
        "event_log": [
            {"event_type": "finish_task", "module": "Review", "payload_snapshot": {"submission_status": "complete"}},
            {"event_type": "finish_task", "module": "Review", "payload_snapshot": {"submission_status": "complete"}},
        ]
    }

    result = evaluate_corpdesk(task, build_server_state(task.task_id, example))

    assert result.correct is False
    assert result.terminal is True
    assert result.details == "Multiple review submissions detected"


def test_asset_replacement_tasks_fail_if_inventory_pool_is_set_during_intake():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_041")
    example = RAW_TASKS_BY_ID["corpdesk_v1_041"]["_audit"]["valid_examples"][0]

    invalid_example = {
        **example,
        "requests": [{**example["requests"][0], "source_inventory_pool": "POOL-LAP-LEN14-BER"}],
        "inventory_reservations": [{"pool_id": "POOL-LAP-LEN14-BER", "record_id": example["requests"][0]["record_id"]}],
    }

    result = evaluate_corpdesk(task, build_server_state(task.task_id, invalid_example))

    assert result.correct is False
    assert result.terminal is True
    assert "source_inventory_pool" in result.details or "inventory reservation" in result.details


def test_fractional_reward_counts_passed_corpdesk_evaluators_before_finish():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_001")

    result = evaluate_corpdesk(
        task,
        build_server_state(task.task_id, {}),
        reward_mode="fractional",
    )

    assert result.correct is False
    assert result.terminal is False
    assert result.total_points >= len(task.eval or task.eval_config.get("eval", []))
    assert 0.0 <= result.score <= 1.0


def test_create_request_record_checks_omit_event_level_duplicate_fields():
    request = _approved_request(
        "999",
        1,
        employee_name="Linh Pham",
        item_id="CAT-FIGMA",
        config={"access_level": "viewer", "duration_days": "90"},
        reason_code="vendor_collaboration",
    )

    checks = _request_checks(request)
    fields = {check["field"] for check in checks}

    assert "linked_employee_id" not in fields
    assert "catalog_item_id" not in fields
    assert "reason_code" not in fields
    assert "source" not in fields
    assert "approval_status" in fields


def test_unrelated_brief_completion_fails_assignment_driven_noop_task():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_045")
    valid_example = deepcopy(RAW_TASKS_BY_ID[task.task_id]["_audit"]["valid_examples"][0])
    extra_brief = {
        "brief_id": "BRF-99990",
        "record_id": "BRF-99990",
        "record_type": "brief",
        "title": "Unrelated stale assignment",
        "summary": "This brief should not be closed by the task.",
        "status": "open",
        "completion_code": "",
        "detail_sections": [],
        "context_links": [],
        "target_record_ids": [],
        "created_at_iso": "2025-03-01T09:00:00Z",
        "completed_at_iso": None,
    }
    invalid_example = {
        **valid_example,
        "setup_config": {"seed_briefs": [extra_brief]},
        "event_log": [
            {
                "event_type": "complete_brief",
                "module": "Assignments",
                "target_record_type": "brief",
                "target_record_id": "BRF-99990",
                "touched_record_ids": ["BRF-99990"],
                "updated_fields": ["status", "completion_code", "completed_at_iso"],
                "payload_snapshot": {"completion_code": "handled"},
            },
            *valid_example["event_log"],
        ],
    }

    result = evaluate_corpdesk(task, build_server_state(task.task_id, invalid_example))

    assert result.correct is False
    assert "Unexpected mutation target" in result.details or "Unexpected touched records" in result.details


def test_wrong_reason_code_fails_single_request_routing_task():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_032")
    valid_example = deepcopy(RAW_TASKS_BY_ID[task.task_id]["_audit"]["valid_examples"][0])
    invalid_example = {
        **valid_example,
        "requests": [{**valid_example["requests"][0], "reason_code": "office_move_transfer"}],
    }

    result = evaluate_corpdesk(task, build_server_state(task.task_id, invalid_example))

    assert result.correct is False
    assert "reason_code" in result.details


def test_bogus_incident_relations_fail_dependency_disambiguation_task():
    registry = TaskRegistry()
    task = registry.get("corpdesk_v1_089")
    valid_example = deepcopy(RAW_TASKS_BY_ID[task.task_id]["_audit"]["valid_examples"][0])
    invalid_example = {
        **valid_example,
        "incidents": [
            {
                **valid_example["incidents"][0],
                "duplicate_of": "INC-6991",
                "parent_record_id": "INC-6991",
            }
        ],
    }

    result = evaluate_corpdesk(task, build_server_state(task.task_id, invalid_example))

    assert result.correct is False
    assert "duplicate_of" in result.details or "parent_record_id" in result.details
