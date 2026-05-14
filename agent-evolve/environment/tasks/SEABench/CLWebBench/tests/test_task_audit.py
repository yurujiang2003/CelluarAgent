"""Generic task audit tests driven by task YAML metadata."""

from __future__ import annotations

import pytest

from .task_audit import (
    RAW_TASKS,
    TASK_REGISTRY,
    canonicalize_check,
    evaluate_example,
)


def _task_id(raw_task: dict) -> str:
    return raw_task["task_id"]


def _example_id(task_id: str, example: dict) -> str:
    return f"{task_id}:{example['name']}"


def _iter_examples(example_key: str):
    for raw_task in RAW_TASKS:
        for example in raw_task["_audit"].get(example_key, []):
            yield pytest.param(raw_task["task_id"], example, id=_example_id(raw_task["task_id"], example))


def _iter_evidence():
    for raw_task in RAW_TASKS:
        for index, evidence in enumerate(raw_task["_audit"].get("evidence", []), start=1):
            evidence_id = f"{raw_task['task_id']}:evidence-{index}"
            yield pytest.param(raw_task, evidence, id=evidence_id)


def test_registry_ids_match_raw_task_yaml():
    raw_ids = [raw_task["task_id"] for raw_task in RAW_TASKS]
    registry_ids = [task.task_id for task in TASK_REGISTRY.list_by_env("shopping")]

    assert registry_ids == raw_ids


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_every_task_declares_reusable_audit_metadata(raw_task):
    audit = raw_task.get("_audit")

    assert audit is not None
    assert "task_role" in audit
    assert audit.get("requirements")
    assert audit.get("valid_examples")


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_requirements_are_mapped_back_to_instruction_clauses(raw_task):
    audit = raw_task["_audit"]
    authored_checks = {
        canonicalize_check(check)
        for check in raw_task["eval_config"]["checks"]
    }
    mapped_checks = []

    for requirement in audit["requirements"]:
        assert requirement["text"] in raw_task["instruction"]
        mapped_checks.extend(requirement.get("checks", []))

    assert {canonicalize_check(check) for check in mapped_checks} == authored_checks


@pytest.mark.parametrize(("task_id", "example"), list(_iter_examples("valid_examples")))
def test_valid_audit_examples_pass_runtime_evaluation(task_id: str, example: dict):
    result = evaluate_example(task_id, example)

    assert result.correct is True, result.details


@pytest.mark.parametrize(("task_id", "example"), list(_iter_examples("invalid_examples")))
def test_invalid_audit_examples_fail_runtime_evaluation(task_id: str, example: dict):
    result = evaluate_example(task_id, example)

    assert result.correct is False
    expected_reason = example.get("expected_reason_contains")
    if expected_reason:
        assert expected_reason in result.details


@pytest.mark.parametrize(("raw_task", "evidence"), list(_iter_evidence()))
def test_evidence_pages_show_the_expected_clues(client, raw_task: dict, evidence: dict):
    response = client.get(evidence["path"])
    html = response.get_data(as_text=True)

    assert response.status_code == 200

    for contains in evidence.get("contains", []):
        text = contains["text"]
        count_at_least = contains.get("count_at_least", 1)
        assert html.count(text) >= count_at_least, (raw_task["task_id"], text)

    for ordered_pair in evidence.get("ordered_pairs", []):
        assert html.index(ordered_pair["first"]) < html.index(ordered_pair["second"])
