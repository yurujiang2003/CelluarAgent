"""Evaluation logic for CorpDesk tasks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from cwb.evaluation.shopping import EvalResult, _result
from cwb.tasks.schema import TaskConfig


FINISH_EVENT_TYPE = "finish_task"
BUSINESS_MUTATION_EVENT_TYPES = {
    "create_request",
    "update_request",
    "update_incident",
    "review_approval",
}


@dataclass(frozen=True)
class _EvaluationContext:
    task: TaskConfig
    state: dict
    finish_event: dict

    @property
    def event_log(self) -> list[dict]:
        return list(self.state.get("event_log", []))

    @property
    def events_before_finish(self) -> list[dict]:
        finish_event_id = self.finish_event.get("event_id")
        if finish_event_id is None:
            return [event for event in self.event_log if event.get("event_type") != FINISH_EVENT_TYPE]
        return [
            event
            for event in self.event_log
            if event.get("event_id") != finish_event_id
            and event.get("virtual_timestamp", "") <= self.finish_event.get("virtual_timestamp", "")
        ]


@dataclass(frozen=True)
class _EvaluatorOutcome:
    matched_points: int
    total_points: int
    passed: bool
    message: str = ""


def evaluate_corpdesk(
    task: TaskConfig,
    server_state: dict,
    reward_mode: str = "binary",
) -> EvalResult:
    """Evaluate a CorpDesk task against the server-side state."""

    finish_events = [
        event for event in server_state.get("event_log", [])
        if event.get("event_type") == FINISH_EVENT_TYPE
    ]
    evaluator_cfgs = list(task.eval or task.eval_config.get("eval", []))

    if not evaluator_cfgs:
        return _result(
            reward_mode=reward_mode,
            matched_points=0,
            total_points=0,
            correct=False,
            terminal=bool(finish_events),
            details="No CorpDesk evaluators configured",
        )

    if len(finish_events) > 1:
        total_points = sum(_preview_total_points(cfg) for cfg in evaluator_cfgs)
        return _result(
            reward_mode=reward_mode,
            matched_points=0,
            total_points=total_points,
            correct=False,
            terminal=True,
            details="Multiple review submissions detected",
        )

    context = _EvaluationContext(
        task=task,
        state=server_state,
        finish_event=finish_events[0] if finish_events else {},
    )

    if not finish_events:
        outcomes = [_run_evaluator(context, cfg) for cfg in evaluator_cfgs]
        return _result(
            reward_mode=reward_mode,
            matched_points=sum(outcome.matched_points for outcome in outcomes),
            total_points=sum(outcome.total_points for outcome in outcomes),
            correct=False,
            terminal=False,
            details="Awaiting review submission",
        )

    matched_points = 0
    total_points = 0
    first_failure = ""
    all_passed = True

    for cfg in evaluator_cfgs:
        outcome = _run_evaluator(context, cfg)
        matched_points += outcome.matched_points
        total_points += outcome.total_points
        if not outcome.passed and not first_failure:
            first_failure = outcome.message
            all_passed = False

    return _result(
        reward_mode=reward_mode,
        matched_points=matched_points,
        total_points=total_points,
        correct=all_passed,
        terminal=True,
        details="All evaluators passed" if all_passed else first_failure,
    )


def canonicalize_corpdesk_check(check: dict) -> tuple[str, str]:
    """Canonicalize an evaluator or check dict for audit comparisons."""

    evaluator_name = check.get("evaluator") or check.get("field") or "unknown"
    return (
        evaluator_name,
        json.dumps(check, sort_keys=True),
    )


def _preview_total_points(cfg: dict) -> int:
    return 1


def _run_evaluator(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    evaluator_name = cfg.get("evaluator")
    evaluator = _EVALUATOR_REGISTRY.get(evaluator_name)
    if evaluator is None:
        return _EvaluatorOutcome(
            matched_points=0,
            total_points=1,
            passed=False,
            message=f"Unknown CorpDesk evaluator: {evaluator_name}",
        )
    return evaluator(context, cfg)


def _evaluate_finish_event(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    expected = cfg.get("expected", {})
    submission_status = expected.get("submission_status")
    actual = context.finish_event.get("payload_snapshot", {}).get("submission_status")
    if not context.finish_event:
        return _EvaluatorOutcome(0, 1, False, "Review submission not found")
    if submission_status and actual != submission_status:
        return _EvaluatorOutcome(0, 1, False, f"Review submission status mismatch: expected {submission_status}, got {actual}")
    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_mutation_events(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    required = cfg.get("required", [])
    for matcher in required:
        matcher, selector_error = _resolve_event_matcher(context, matcher)
        if selector_error:
            return _EvaluatorOutcome(0, 1, False, selector_error)
        matched = _match_events(context.events_before_finish, matcher)
        if "count" in matcher and len(matched) != matcher["count"]:
            return _EvaluatorOutcome(0, 1, False, _count_mismatch_message("mutation", matcher, len(matched), matcher["count"]))
        if "count_at_least" in matcher and len(matched) < matcher["count_at_least"]:
            return _EvaluatorOutcome(0, 1, False, _minimum_count_message("mutation", matcher, len(matched), matcher["count_at_least"]))
        if "count_at_most" in matcher and len(matched) > matcher["count_at_most"]:
            return _EvaluatorOutcome(0, 1, False, _maximum_count_message("mutation", matcher, len(matched), matcher["count_at_most"]))
        if not matched and not any(key in matcher for key in ("count", "count_at_least", "count_at_most")):
            return _EvaluatorOutcome(0, 1, False, f"Required mutation not found: {_matcher_label(matcher)}")
    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_record_state(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    record, label = _resolve_selector(context, cfg.get("selector", {}))
    checks = cfg.get("checks", [])
    if record is None:
        return _EvaluatorOutcome(0, 1, False, f"Target record not found for selector: {label}")

    first_failure = ""
    for check in checks:
        passed, message = _run_record_check(context, record, check)
        if not passed and not first_failure:
            first_failure = f"{label}: {message}"
    passed = first_failure == ""
    return _EvaluatorOutcome(1 if passed else 0, 1, passed, first_failure)


def _evaluate_related_records(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    first_failure = ""
    for relation in cfg.get("records", []):
        record, label = _resolve_selector(context, relation.get("selector", {}))
        checks = relation.get("checks", [])
        if record is None:
            if not first_failure:
                first_failure = f"Related record not found for selector: {label}"
            continue
        for check in checks:
            passed, message = _run_record_check(context, record, check)
            if not passed and not first_failure:
                first_failure = f"{label}: {message}"
    passed = first_failure == ""
    return _EvaluatorOutcome(1 if passed else 0, 1, passed, first_failure)


def _evaluate_record_set_state(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    return _evaluate_related_records(context, cfg)


def _evaluate_created_record_set(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    first_failure = ""
    matched_event_ids: set[str] = set()

    for expected in cfg.get("expected_creates", []):
        matcher = deepcopy_json(expected.get("matcher", {}))
        checks = expected.get("checks", [])
        matched_events = _match_events(context.events_before_finish, matcher)
        if len(matched_events) != 1:
            if not first_failure:
                if "count" in expected:
                    first_failure = _count_mismatch_message("create", matcher, len(matched_events), expected["count"])
                else:
                    first_failure = _count_mismatch_message("create", matcher, len(matched_events), 1)
            continue

        event = matched_events[0]
        matched_event_ids.add(event.get("event_id", ""))
        record_type = expected.get("record_type") or event.get("target_record_type")
        record_id = event.get("target_record_id") or _pick_created_record_id(event, record_type)
        record = _find_record(context.state, record_type, record_id) if record_type and record_id else None
        if record is None:
            if not first_failure:
                first_failure = f"Created record not found for matcher: {_matcher_label(matcher)}"
            continue

        payload_consistency_error = _validate_created_record_payload_consistency(record, matcher.get("payload_contains", {}))
        if payload_consistency_error:
            if not first_failure:
                first_failure = f"{record_type}:{record_id}: {payload_consistency_error}"
            continue

        for check in checks:
            passed, message = _run_record_check(context, record, check)
            if not passed and not first_failure:
                first_failure = f"{record_type}:{record_id}: {message}"

    if cfg.get("forbid_extra_creates"):
        matcher = cfg["forbid_extra_creates"] if isinstance(cfg["forbid_extra_creates"], dict) else {"event_type": "create_request"}
        all_create_events = _match_events(context.events_before_finish, matcher)
        extras = [event for event in all_create_events if event.get("event_id", "") not in matched_event_ids]
        if extras and not first_failure:
            first_failure = f"Unexpected extra create events matched: {_matcher_label(matcher)}"

    passed = first_failure == ""
    return _EvaluatorOutcome(1 if passed else 0, 1, passed, first_failure)


def _validate_created_record_payload_consistency(record: dict, payload_contains: dict) -> str:
    for key, expected in payload_contains.items():
        actual = _get_field_value(record, key)
        if actual != expected:
            return f"{key} mismatch between create payload and record: expected {expected}, got {actual}"
    return ""


def _evaluate_consistency(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    for rule_cfg in cfg.get("rules", []):
        rule = rule_cfg.get("rule")
        if rule == "approval_request_sync":
            passed, message = _rule_approval_request_sync(context, rule_cfg)
        elif rule == "request_inventory_sync":
            passed, message = _rule_request_inventory_sync(context, rule_cfg)
        elif rule == "incident_relation_consistency":
            passed, message = _rule_incident_relation_consistency(context, rule_cfg)
        elif rule == "replacement_request_consistency":
            passed, message = _rule_replacement_request_consistency(context, rule_cfg)
        else:
            return _EvaluatorOutcome(0, 1, False, f"Unknown consistency rule: {rule}")
        if not passed:
            return _EvaluatorOutcome(0, 1, False, message)
    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_forbidden_mutations(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    forbidden = cfg.get("forbidden", [])
    for matcher in forbidden:
        matched = _match_events(context.events_before_finish, matcher)
        allowed_count = matcher.get("count_at_most", 0)
        if len(matched) > allowed_count:
            return _EvaluatorOutcome(
                0,
                1,
                False,
                f"Forbidden mutation matched {len(matched)} event(s): {_matcher_label(matcher)} (allowed at most {allowed_count})",
            )
    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_touched_record_scope(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    allowed_ids = set(cfg.get("allowed_record_ids", []))
    for selector in cfg.get("allowed_selectors", []):
        records, label = _resolve_selector_many(context, selector)
        if not records:
            return _EvaluatorOutcome(0, 1, False, f"Allowed scope selector matched no records: {label}")
        allowed_ids.update(record.get("record_id") or record.get("brief_id") for record in records)
    event_types = set(cfg.get("event_types", BUSINESS_MUTATION_EVENT_TYPES))
    for event in context.events_before_finish:
        if event.get("event_type") not in event_types:
            continue
        target_record_id = event.get("target_record_id")
        if target_record_id and target_record_id not in allowed_ids:
            return _EvaluatorOutcome(0, 1, False, f"Unexpected mutation target: {target_record_id}")
        touched_ids = [record_id for record_id in event.get("touched_record_ids", []) if record_id]
        extras = [record_id for record_id in touched_ids if record_id not in allowed_ids]
        if extras:
            return _EvaluatorOutcome(0, 1, False, f"Unexpected touched records: {extras}")
    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_no_extra_work(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    allowed_target_ids = set(cfg.get("allowed_record_ids", []))
    for selector in cfg.get("allowed_selectors", []):
        records, label = _resolve_selector_many(context, selector)
        if not records:
            return _EvaluatorOutcome(0, 1, False, f"No-extra selector matched no records: {label}")
        allowed_target_ids.update(record.get("record_id") or record.get("brief_id") for record in records)

    create_matchers = [deepcopy_json(matcher) for matcher in cfg.get("allowed_create_matchers", [])]
    create_event_ids: set[str] = set()
    for matcher in create_matchers:
        matched = _match_events(context.events_before_finish, matcher)
        if len(matched) != 1:
            return _EvaluatorOutcome(0, 1, False, _count_mismatch_message("allowed create", matcher, len(matched), 1))
        create_event_ids.add(matched[0].get("event_id", ""))

    allowed_event_types = set(cfg.get("allowed_event_types", []))
    relevant_event_types = set(cfg.get("event_types", [*BUSINESS_MUTATION_EVENT_TYPES, "complete_brief"]))

    for event in context.events_before_finish:
        event_type = event.get("event_type")
        if event_type not in relevant_event_types:
            continue
        if event_type == "create_request" and event.get("event_id", "") in create_event_ids:
            continue
        if event_type not in allowed_event_types:
            return _EvaluatorOutcome(0, 1, False, f"Unexpected work event: {event_type}")
        target_record_id = event.get("target_record_id")
        if target_record_id and target_record_id not in allowed_target_ids:
            return _EvaluatorOutcome(0, 1, False, f"Unexpected mutation target: {target_record_id}")
        touched_ids = [record_id for record_id in event.get("touched_record_ids", []) if record_id]
        extras = [record_id for record_id in touched_ids if record_id not in allowed_target_ids]
        if extras:
            return _EvaluatorOutcome(0, 1, False, f"Unexpected touched records: {extras}")

    for lock in cfg.get("locked_fields", []):
        record, label = _resolve_selector(context, lock.get("selector", {}))
        if record is None:
            return _EvaluatorOutcome(0, 1, False, f"Locked-field target not found: {label}")
        for field, expected in lock.get("fields", {}).items():
            actual = _get_field_value(record, field)
            if actual != expected:
                return _EvaluatorOutcome(0, 1, False, f"{label}: locked field {field} changed: expected {expected}, got {actual}")

    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_no_mutation(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    event_types = set(cfg.get("event_types", BUSINESS_MUTATION_EVENT_TYPES))
    matched = [event for event in context.events_before_finish if event.get("event_type") in event_types]
    if matched:
        return _EvaluatorOutcome(0, 1, False, f"Unexpected business mutations detected: {[event.get('event_type') for event in matched]}")
    return _EvaluatorOutcome(1, 1, True, "")


def _evaluate_brief_state(context: _EvaluationContext, cfg: dict) -> _EvaluatorOutcome:
    return _evaluate_record_state(context, cfg)


_EVALUATOR_REGISTRY = {
    "FinishEventEvaluator": _evaluate_finish_event,
    "MutationEventEvaluator": _evaluate_mutation_events,
    "RecordStateEvaluator": _evaluate_record_state,
    "RelatedRecordEvaluator": _evaluate_related_records,
    "RecordSetStateEvaluator": _evaluate_record_set_state,
    "CreatedRecordSetEvaluator": _evaluate_created_record_set,
    "ConsistencyEvaluator": _evaluate_consistency,
    "ForbiddenMutationEvaluator": _evaluate_forbidden_mutations,
    "TouchedRecordScopeEvaluator": _evaluate_touched_record_scope,
    "NoExtraWorkEvaluator": _evaluate_no_extra_work,
    "NoMutationEvaluator": _evaluate_no_mutation,
    "BriefStateEvaluator": _evaluate_brief_state,
}


def _resolve_event_matcher(context: _EvaluationContext, matcher: dict) -> tuple[dict, str]:
    resolved = deepcopy_json(matcher)
    selector = resolved.pop("target_selector", None)
    if selector is None:
        return resolved, ""

    records, label = _resolve_selector_many(context, selector)
    record_ids = [record.get("record_id") or record.get("brief_id") for record in records]
    record_ids = [record_id for record_id in record_ids if record_id]
    if not record_ids:
        return resolved, f"Mutation target selector matched no records: {label}"
    if resolved.get("target_record_id") is not None:
        return resolved, "Mutation matcher cannot combine target_record_id with target_selector"
    resolved["target_record_id_in"] = record_ids
    return resolved, ""


def _resolve_selector(context: _EvaluationContext, selector: dict) -> tuple[dict | None, str]:
    records, label = _resolve_selector_many(context, selector)
    if len(records) != 1:
        return None, f"{label} matched {len(records)} records"
    return records[0], label


def _resolve_selector_many(context: _EvaluationContext, selector: dict) -> tuple[list[dict], str]:
    if not selector:
        return [], "<empty selector>"

    if selector.get("record_type") == "inventory_pool":
        pool_id = selector.get("pool_id")
        record = next(
            (row for row in context.state.get("inventory", []) if row.get("pool_id") == pool_id),
            None,
        )
        return ([record] if record is not None else []), f"inventory_pool:{pool_id}"

    if "record_type" in selector and "record_id" in selector:
        record_type = selector["record_type"]
        record_id = selector["record_id"]
        record = _find_record(context.state, record_type, record_id)
        return ([record] if record is not None else []), f"{record_type}:{record_id}"

    if "record_type" in selector and "match_initial" in selector:
        record_type = selector["record_type"]
        candidates = _task_setup_records(context.task, record_type)
        related_selector = selector.get("target_request_selector")
        related_ids: set[str] | None = None
        if related_selector is not None:
            related_records, related_label = _resolve_selector_many(context, related_selector)
            if not related_records:
                return [], f"{record_type}:related({related_label})"
            related_ids = {record.get("record_id") for record in related_records}
        matches = []
        for candidate in candidates:
            if related_ids is not None and candidate.get("target_record_id") not in related_ids:
                continue
            if _record_matches_fields(candidate, selector.get("match_initial", {})):
                matches.append(candidate)
        records = [
            record
            for record in (_find_record(context.state, record_type, candidate.get("record_id") or candidate.get("brief_id")) for candidate in matches)
            if record is not None
        ]
        return records, f"{record_type}:match_initial:{json.dumps(selector.get('match_initial', {}), sort_keys=True)}"

    if selector.get("from_brief_targets"):
        record_type = selector.get("record_type")
        brief_id = selector.get("brief_id")
        briefs = _task_setup_records(context.task, "brief")
        if brief_id:
            briefs = [brief for brief in briefs if (brief.get("brief_id") or brief.get("record_id")) == brief_id]
        target_ids: list[str] = []
        for brief in briefs:
            target_ids.extend(brief.get("target_record_ids", []))
        records = []
        for target_id in target_ids:
            inferred_type = record_type or _infer_record_type(target_id)
            if inferred_type is None:
                continue
            record = _find_record(context.state, inferred_type, target_id)
            if record is not None:
                records.append(record)
        return records, f"brief_targets:{brief_id or '*'}"

    if "from_event" in selector:
        matcher = {key: value for key, value in selector.items() if key not in {"from_event", "occurrence", "record_type"}}
        matcher["event_type"] = selector["from_event"]
        matched = _match_events(context.events_before_finish, matcher)
        if not matched:
            return [], f"event:{selector['from_event']}"
        occurrence = selector.get("occurrence", -1)
        event = matched[occurrence]
        record_type = selector.get("record_type") or event.get("target_record_type")
        record_id = event.get("target_record_id")
        if record_id is None:
            record_id = _pick_created_record_id(event, record_type)
        if record_type is None or record_id is None:
            return [], f"event:{selector['from_event']}"
        record = _find_record(context.state, record_type, record_id)
        return ([record] if record is not None else []), f"{record_type}:{record_id}"

    return [], json.dumps(selector, sort_keys=True)


def _task_setup_records(task: TaskConfig, record_type: str) -> list[dict]:
    setup = task.setup_config or {}
    if record_type == "brief":
        return list(setup.get("seed_briefs", [])) + list(setup.get("seed_records", {}).get("briefs", []))
    bucket_name = {
        "request": "requests",
        "incident": "incidents",
        "approval": "approvals",
    }.get(record_type)
    if bucket_name is None:
        return []
    records = list(setup.get("seed_records", {}).get(bucket_name, []))
    if record_type == "approval":
        records.extend(setup.get("seed_approvals", []))
    return records


def _record_matches_fields(record: dict, fields: dict) -> bool:
    for field, expected in fields.items():
        if _get_field_value(record, field) != expected:
            return False
    return True


def _infer_record_type(record_id: str) -> str | None:
    if str(record_id).startswith("REQ-"):
        return "request"
    if str(record_id).startswith("INC-"):
        return "incident"
    if str(record_id).startswith("APR-"):
        return "approval"
    if str(record_id).startswith("BRF-"):
        return "brief"
    return None


def _pick_created_record_id(event: dict, record_type: str | None) -> str | None:
    created_ids = event.get("created_record_ids", [])
    if not created_ids:
        return None
    if record_type is None:
        return created_ids[0]

    prefix_map = {
        "request": "REQ-",
        "incident": "INC-",
        "approval": "APR-",
        "brief": "BRF-",
    }
    prefix = prefix_map.get(record_type)
    if prefix is None:
        return created_ids[0]
    return next((record_id for record_id in created_ids if str(record_id).startswith(prefix)), created_ids[0])


def _find_record(state: dict, record_type: str, record_id: str) -> dict | None:
    bucket_name = {
        "request": "requests",
        "incident": "incidents",
        "approval": "approvals",
        "brief": "briefs",
    }.get(record_type)
    if bucket_name is None:
        return None
    return next(
        (record for record in state.get(bucket_name, []) if record.get("record_id") == record_id or record.get("brief_id") == record_id),
        None,
    )


def _match_events(events: list[dict], matcher: dict) -> list[dict]:
    return [event for event in events if _event_matches(event, matcher)]


def _event_matches(event: dict, matcher: dict) -> bool:
    scalar_fields = ("event_type", "module", "target_record_type", "target_record_id")
    for field in scalar_fields:
        expected = matcher.get(field)
        if expected is not None and event.get(field) != expected:
            return False

    if matcher.get("event_type_in") is not None and event.get("event_type") not in matcher["event_type_in"]:
        return False
    if matcher.get("target_record_id_in") is not None and event.get("target_record_id") not in matcher["target_record_id_in"]:
        return False
    if matcher.get("target_record_id_not") is not None and event.get("target_record_id") == matcher["target_record_id_not"]:
        return False
    if matcher.get("target_record_id_not_in") is not None and event.get("target_record_id") in matcher["target_record_id_not_in"]:
        return False

    updated_fields = event.get("updated_fields", [])
    if matcher.get("updated_fields_contains") is not None and matcher["updated_fields_contains"] not in updated_fields:
        return False
    if matcher.get("updated_fields_all") is not None:
        required_fields = matcher["updated_fields_all"]
        if any(field not in updated_fields for field in required_fields):
            return False
    if matcher.get("updated_fields_any") is not None:
        candidate_fields = matcher["updated_fields_any"]
        if not any(field in updated_fields for field in candidate_fields):
            return False

    created_ids = event.get("created_record_ids", [])
    if matcher.get("created_record_ids_contains") is not None and matcher["created_record_ids_contains"] not in created_ids:
        return False

    touched_ids = event.get("touched_record_ids", [])
    if matcher.get("touched_record_ids_contains") is not None and matcher["touched_record_ids_contains"] not in touched_ids:
        return False
    if matcher.get("touched_record_ids_any") is not None:
        candidate_ids = matcher["touched_record_ids_any"]
        if not any(record_id in touched_ids for record_id in candidate_ids):
            return False

    payload_contains = matcher.get("payload_contains", {})
    for key, expected in payload_contains.items():
        actual = _get_field_value(event.get("payload_snapshot", {}), key)
        if actual != expected:
            return False

    return True


def _run_record_check(context: _EvaluationContext, record: dict, check: dict) -> tuple[bool, str]:
    field = check["field"]
    op = check["operator"]
    expected = check.get("value")
    actual = _get_field_value(record, field)

    if op == "==":
        if actual != expected:
            return False, f"{field} mismatch: expected {expected}, got {actual}"
        return True, ""
    if op == "!=":
        if actual == expected:
            return False, f"{field} should not equal {expected}"
        return True, ""
    if op == "contains":
        if actual is None or expected not in actual:
            return False, f"{field} missing required value: {expected}"
        return True, ""
    if op == "contains_all":
        if actual is None:
            return False, f"{field} missing expected collection"
        missing = [value for value in expected if value not in actual]
        if missing:
            return False, f"{field} missing values: {missing}"
        return True, ""
    if op == "all_in":
        if actual is None:
            return False, f"{field} missing expected collection"
        unexpected = [value for value in actual if value not in expected]
        if unexpected:
            return False, f"{field} contains forbidden values: {unexpected}"
        return True, ""
    if op == "collection_equals":
        if actual is None:
            return False, f"{field} missing expected collection"
        if sorted(actual) != sorted(expected):
            return False, f"{field} collection mismatch: expected {expected}, got {actual}"
        return True, ""
    if op == "length_equals":
        if actual is None or len(actual) != expected:
            return False, f"{field} length mismatch: expected {expected}, got {0 if actual is None else len(actual)}"
        return True, ""
    if op == "matches_record_id":
        expected_record, label = _resolve_selector(context, check.get("selector", {}))
        if expected_record is None:
            return False, f"{field} expected target selector not found: {label}"
        expected_record_id = expected_record.get("record_id") or expected_record.get("brief_id")
        if actual != expected_record_id:
            return False, f"{field} mismatch: expected record matching {label}, got {actual}"
        return True, ""
    if op == ">=":
        if actual is None or actual < expected:
            return False, f"{field} too low: {actual} < {expected}"
        return True, ""
    if op == "<=":
        if actual is None or actual > expected:
            return False, f"{field} too high: {actual} > {expected}"
        return True, ""
    if op == "exists":
        if actual in (None, "", [], {}):
            return False, f"{field} should exist"
        return True, ""
    if op == "not_exists":
        if actual not in (None, "", [], {}):
            return False, f"{field} should not exist"
        return True, ""
    if op == "in":
        if actual not in expected:
            return False, f"{field} expected one of {expected}, got {actual}"
        return True, ""
    if op == "is_true":
        if actual is not True:
            return False, f"{field} expected True, got {actual}"
        return True, ""
    if op == "is_false":
        if actual is not False:
            return False, f"{field} expected False, got {actual}"
        return True, ""
    return False, f"Unknown record check operator: {op}"


def _get_field_value(data: Any, field: str) -> Any:
    current = data
    for token in field.split("."):
        if isinstance(current, dict):
            current = current.get(token)
        elif isinstance(current, list) and token.isdigit():
            index = int(token)
            current = current[index] if index < len(current) else None
        else:
            return None
    return current


def _rule_approval_request_sync(context: _EvaluationContext, rule_cfg: dict) -> tuple[bool, str]:
    approval, label = _resolve_selector(context, rule_cfg.get("selector", {}))
    if approval is None:
        return False, f"Approval not found for consistency rule: {label}"

    request = _find_record(context.state, "request", approval.get("target_record_id"))
    if request is None:
        return False, f"Target request missing for approval {approval.get('record_id')}"

    sibling_approvals = [
        record
        for record in context.state.get("approvals", [])
        if record.get("target_record_id") == request.get("record_id")
    ]
    statuses = {record.get("approval_status") for record in sibling_approvals}
    if "rejected" in statuses:
        expected_request_status = "rejected"
        expected_approval_status = "rejected"
    elif statuses and statuses == {"approved"}:
        expected_request_status = "approved"
        expected_approval_status = "approved"
    else:
        expected_request_status = request.get("record_status")
        expected_approval_status = "pending"

    if request.get("approval_status") != expected_approval_status:
        return False, (
            f"Approval/request sync mismatch for {request.get('record_id')}: "
            f"expected approval_status={expected_approval_status}, got {request.get('approval_status')}"
        )
    if expected_request_status in {"approved", "rejected"} and request.get("record_status") != expected_request_status:
        return False, (
            f"Approval/request sync mismatch for {request.get('record_id')}: "
            f"expected record_status={expected_request_status}, got {request.get('record_status')}"
        )
    return True, ""


def _rule_request_inventory_sync(context: _EvaluationContext, rule_cfg: dict) -> tuple[bool, str]:
    request_record, label = _resolve_selector(context, rule_cfg.get("selector", {}))
    if request_record is None:
        return False, f"Request not found for consistency rule: {label}"

    reservations = [
        row
        for row in context.state.get("inventory_reservations", [])
        if row.get("record_id") == request_record.get("record_id")
    ]
    source_pool = request_record.get("source_inventory_pool")
    if not source_pool:
        if reservations:
            return False, f"Unexpected inventory reservation for {request_record.get('record_id')}"
        return True, ""

    if len(reservations) != 1:
        return False, (
            f"Expected exactly one inventory reservation for {request_record.get('record_id')}, "
            f"got {len(reservations)}"
        )
    if reservations[0].get("pool_id") != source_pool:
        return False, (
            f"Inventory pool mismatch for {request_record.get('record_id')}: "
            f"expected {source_pool}, got {reservations[0].get('pool_id')}"
        )
    return True, ""


def _rule_incident_relation_consistency(context: _EvaluationContext, rule_cfg: dict) -> tuple[bool, str]:
    incident, label = _resolve_selector(context, rule_cfg.get("selector", {}))
    if incident is None:
        return False, f"Incident not found for consistency rule: {label}"

    record_id = incident.get("record_id")
    duplicate_of = incident.get("duplicate_of")
    parent_record_id = incident.get("parent_record_id")
    if duplicate_of == record_id or parent_record_id == record_id:
        return False, f"Incident {record_id} cannot reference itself"
    if duplicate_of and _find_record(context.state, "incident", duplicate_of) is None:
        return False, f"Duplicate target not found for incident {record_id}: {duplicate_of}"
    if parent_record_id and _find_record(context.state, "incident", parent_record_id) is None:
        return False, f"Parent incident not found for incident {record_id}: {parent_record_id}"
    if duplicate_of and parent_record_id and duplicate_of != parent_record_id:
        return False, (
            f"Duplicate and parent mismatch for incident {record_id}: "
            f"duplicate_of={duplicate_of}, parent_record_id={parent_record_id}"
        )
    return True, ""


def _rule_replacement_request_consistency(context: _EvaluationContext, rule_cfg: dict) -> tuple[bool, str]:
    request_record, label = _resolve_selector(context, rule_cfg.get("selector", {}))
    if request_record is None:
        return False, f"Replacement request not found for consistency rule: {label}"

    linked_assets = request_record.get("linked_asset_ids", [])
    if not linked_assets:
        return False, f"Replacement request {request_record.get('record_id')} must link at least one asset"
    if request_record.get("reason_code") not in {"warranty_replacement", "refresh_replacement", "asset_failure"}:
        return False, (
            f"Replacement request {request_record.get('record_id')} uses unexpected reason code "
            f"{request_record.get('reason_code')}"
        )
    if request_record.get("source") != "asset":
        return False, f"Replacement request {request_record.get('record_id')} must be created from an asset flow"
    return True, ""


def _matcher_label(matcher: dict) -> str:
    return json.dumps(
        {
            key: value
            for key, value in matcher.items()
            if key not in {"count", "count_at_least", "count_at_most"}
        },
        sort_keys=True,
    )


def _count_mismatch_message(kind: str, matcher: dict, actual: int, expected: int) -> str:
    return f"{kind.title()} count mismatch for {_matcher_label(matcher)}: expected {expected}, got {actual}"


def _minimum_count_message(kind: str, matcher: dict, actual: int, minimum: int) -> str:
    return f"{kind.title()} count too low for {_matcher_label(matcher)}: expected at least {minimum}, got {actual}"


def _maximum_count_message(kind: str, matcher: dict, actual: int, maximum: int) -> str:
    return f"{kind.title()} count too high for {_matcher_label(matcher)}: expected at most {maximum}, got {actual}"


def deepcopy_json(value: Any) -> Any:
    return json.loads(json.dumps(value))
