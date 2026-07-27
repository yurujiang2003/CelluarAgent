"""CorpDesk task audit tests driven by task YAML metadata."""

from __future__ import annotations

from collections import Counter

import pytest
import yaml

from .corpdesk_task_audit import RAW_TASKS, ROOT_DIR, TASK_REGISTRY, evaluate_example


FROZEN_TASKS_PATH = ROOT_DIR / "data" / "tasks" / "corpdesk_tasks_frozen_001_060.yaml"
FROZEN_RAW_TASKS = yaml.safe_load(FROZEN_TASKS_PATH.read_text(encoding="utf-8"))
PRINCIPLES_PATH = ROOT_DIR / "docs" / "corpdesk_evaluation_principles.md"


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


def _walk_eval_config(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, child
            yield from _walk_eval_config(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_eval_config(child)


def test_registry_ids_match_corpdesk_task_yaml():
    raw_ids = [raw_task["task_id"] for raw_task in RAW_TASKS]
    registry_ids = [task.task_id for task in TASK_REGISTRY.list_by_env("corpdesk")]

    assert registry_ids == raw_ids


def test_corpdesk_evaluation_principles_prompt_is_embedded():
    text = PRINCIPLES_PATH.read_text(encoding="utf-8")

    assert "Evaluate task requirements" in text
    assert "Do not keep logical redundancy" in text
    assert "Do not silently fall back to fixed-answer evaluation" in text


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_every_corpdesk_task_declares_reusable_audit_metadata(raw_task):
    audit = raw_task.get("_audit")

    assert audit is not None
    assert audit.get("task_role")
    assert audit.get("subfamily")
    assert audit.get("action_type")
    assert audit.get("workflow_pattern")
    assert audit.get("feasibility")
    assert audit.get("decisive_protocol")
    assert audit.get("evidence_sources")
    assert audit.get("explicit_requirements")
    assert audit.get("valid_examples")
    assert raw_task["start_url"].startswith("/corpdesk/")
    assert raw_task.get("eval")


def test_frozen_first_60_tasks_match_snapshot():
    assert RAW_TASKS[:60] == FROZEN_RAW_TASKS


def test_corpdesk_pack_shape_matches_canonical_132_task_design():
    roles = Counter(raw_task["_audit"]["task_role"] for raw_task in RAW_TASKS)
    subfamilies = Counter((raw_task["_audit"]["task_role"], raw_task["_audit"]["subfamily"]) for raw_task in RAW_TASKS)
    infeasible = Counter(raw_task["_audit"]["feasibility"] for raw_task in RAW_TASKS)
    by_role_feasibility = {(raw_task["_audit"]["task_role"], raw_task["_audit"]["feasibility"]) for raw_task in RAW_TASKS}
    new_tasks = [raw_task for raw_task in RAW_TASKS if int(raw_task["task_id"].rsplit("_", 1)[-1]) >= 61]

    assert len(RAW_TASKS) == 132
    assert set(roles.values()) == {22}
    assert len(subfamilies) == 24
    assert set(subfamilies.values()) == {5, 6}
    assert infeasible["infeasible"] == 12
    assert all(task["_audit"]["feasibility"] == "feasible" for task in new_tasks)
    assert by_role_feasibility == {
        ("policy_grounded_request_authoring", "feasible"),
        ("policy_grounded_request_authoring", "infeasible"),
        ("exception_aware_approval_adjudication", "feasible"),
        ("exception_aware_approval_adjudication", "infeasible"),
        ("service_diagnosis_and_incident_linking", "feasible"),
        ("service_diagnosis_and_incident_linking", "infeasible"),
        ("operational_fulfillment_routing", "feasible"),
        ("operational_fulfillment_routing", "infeasible"),
        ("asset_lifecycle_and_replacement_planning", "feasible"),
        ("asset_lifecycle_and_replacement_planning", "infeasible"),
        ("evidence_driven_record_selection_and_repair", "feasible"),
        ("evidence_driven_record_selection_and_repair", "infeasible"),
    }


def test_legacy_tasks_declare_diversity_metadata():
    required_fields = {
        "start_surface",
        "record_topology",
        "ambiguity_pattern",
        "distractor_shape",
        "decisive_evidence_signature",
        "focal_target_record_ids",
    }
    legacy_tasks = [raw_task for raw_task in RAW_TASKS if int(raw_task["task_id"].rsplit("_", 1)[-1]) <= 60]

    for raw_task in legacy_tasks:
        audit = raw_task["_audit"]
        for field in required_fields:
            assert field in audit, (raw_task["task_id"], field)


def test_legacy_diversity_rule_holds_within_old_subfamilies():
    diversity_fields = [
        "decisive_evidence_signature",
        "record_topology",
        "ambiguity_pattern",
        "distractor_shape",
        "start_surface",
    ]
    grouped: dict[tuple[str, str], list[dict]] = {}
    for raw_task in RAW_TASKS:
        task_num = int(raw_task["task_id"].rsplit("_", 1)[-1])
        if task_num > 60:
            continue
        key = (raw_task["_audit"]["task_role"], raw_task["_audit"]["subfamily"])
        grouped.setdefault(key, []).append(raw_task)

    for key, group in grouped.items():
        assert len({task["_audit"]["start_surface"] for task in group}) >= 3, key
        assert len({task["_audit"]["record_topology"] for task in group}) >= 2, key
        assert len({task["_audit"]["ambiguity_pattern"] for task in group}) >= 2, key
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                differences = sum(left["_audit"][field] != right["_audit"][field] for field in diversity_fields)
                assert differences >= 2, (key, left["task_id"], right["task_id"], differences)


def test_legacy_target_records_are_not_reused():
    seen: dict[str, str] = {}
    for raw_task in RAW_TASKS:
        task_num = int(raw_task["task_id"].rsplit("_", 1)[-1])
        if task_num > 60:
            continue
        for record_id in raw_task["_audit"].get("focal_target_record_ids", []):
            if record_id in seen:
                raise AssertionError(f"{record_id} reused by {seen[record_id]} and {raw_task['task_id']}")
            seen[record_id] = raw_task["task_id"]


def test_expansion_tasks_declare_diversity_metadata():
    required_fields = {
        "start_surface",
        "record_topology",
        "ambiguity_pattern",
        "distractor_shape",
        "decisive_evidence_signature",
        "focal_target_record_ids",
        "expansion_pack",
    }
    new_tasks = [raw_task for raw_task in RAW_TASKS if int(raw_task["task_id"].rsplit("_", 1)[-1]) >= 61]

    for raw_task in new_tasks:
        audit = raw_task["_audit"]
        assert audit["expansion_pack"] == "corpdesk_v1_expansion"
        for field in required_fields:
            assert field in audit, (raw_task["task_id"], field)


def test_expansion_diversity_rule_holds_within_new_subfamilies():
    diversity_fields = [
        "decisive_evidence_signature",
        "record_topology",
        "ambiguity_pattern",
        "distractor_shape",
        "start_surface",
    ]
    grouped: dict[tuple[str, str], list[dict]] = {}
    for raw_task in RAW_TASKS:
        task_num = int(raw_task["task_id"].rsplit("_", 1)[-1])
        if task_num < 61:
            continue
        key = (raw_task["_audit"]["task_role"], raw_task["_audit"]["subfamily"])
        grouped.setdefault(key, []).append(raw_task)

    for key, group in grouped.items():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                differences = sum(left["_audit"][field] != right["_audit"][field] for field in diversity_fields)
                assert differences >= 2, (key, left["task_id"], right["task_id"], differences)


def test_expansion_target_records_are_not_reused():
    seen: dict[str, str] = {}
    for raw_task in RAW_TASKS:
        task_num = int(raw_task["task_id"].rsplit("_", 1)[-1])
        if task_num < 61:
            continue
        for record_id in raw_task["_audit"].get("focal_target_record_ids", []):
            if record_id in seen:
                raise AssertionError(f"{record_id} reused by {seen[record_id]} and {raw_task['task_id']}")
            seen[record_id] = raw_task["task_id"]


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_every_corpdesk_task_uses_finish_event_and_multiple_evaluators(raw_task):
    evaluators = raw_task["eval"]

    assert evaluators[0]["evaluator"] == "FinishEventEvaluator"
    assert len(evaluators) >= 3


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_corpdesk_eval_uses_requirement_selectors_instead_of_fixed_target_ids(raw_task):
    for evaluator in raw_task["eval"]:
        for key, _value in _walk_eval_config(evaluator):
            assert key not in {"record_id", "target_record_id", "allowed_record_ids"}


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_corpdesk_eval_has_no_known_redundant_or_empty_checks(raw_task):
    for evaluator in raw_task["eval"]:
        if evaluator.get("evaluator") == "ConsistencyEvaluator":
            assert all(rule.get("rule") != "incident_relation_consistency" for rule in evaluator.get("rules", []))
        for _key, value in _walk_eval_config(evaluator):
            if isinstance(value, dict):
                assert not (
                    value.get("operator") == "contains_all"
                    and value.get("value") == []
                )


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_corpdesk_eval_uses_single_no_extra_work_point(raw_task):
    evaluators = [cfg["evaluator"] for cfg in raw_task["eval"]]

    assert evaluators.count("NoExtraWorkEvaluator") == 1
    assert "TouchedRecordScopeEvaluator" not in evaluators
    assert "ForbiddenMutationEvaluator" not in evaluators


@pytest.mark.parametrize("raw_task", RAW_TASKS, ids=_task_id)
def test_corpdesk_instruction_mentions_each_explicit_requirement(raw_task):
    for requirement in raw_task["_audit"]["explicit_requirements"]:
        assert requirement["text"] in raw_task["instruction"]


@pytest.mark.parametrize(("task_id", "example"), list(_iter_examples("valid_examples")))
def test_corpdesk_valid_audit_examples_pass_runtime_evaluation(task_id: str, example: dict):
    result = evaluate_example(task_id, example)

    assert result.correct is True, result.details


@pytest.mark.parametrize(("task_id", "example"), list(_iter_examples("invalid_examples")))
def test_corpdesk_invalid_audit_examples_fail_runtime_evaluation(task_id: str, example: dict):
    result = evaluate_example(task_id, example)

    assert result.correct is False
    expected_reason = example.get("expected_reason_contains")
    if expected_reason:
        assert expected_reason in result.details


@pytest.mark.parametrize(("raw_task", "evidence"), list(_iter_evidence()))
def test_corpdesk_evidence_pages_show_expected_clues(client, raw_task: dict, evidence: dict):
    client.post("/api/reset?envs=corpdesk")
    if raw_task.get("setup_config"):
        client.post("/api/corpdesk/seed_state", json=raw_task["setup_config"])
    response = client.get(evidence["path"])
    html = response.get_data(as_text=True)

    assert response.status_code == 200

    for contains in evidence.get("contains", []):
        text = contains["text"]
        count_at_least = contains.get("count_at_least", 1)
        assert html.count(text) >= count_at_least, (raw_task["task_id"], text)
