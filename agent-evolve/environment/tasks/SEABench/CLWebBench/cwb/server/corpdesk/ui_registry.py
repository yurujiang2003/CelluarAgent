"""UI option registry for CorpDesk business labels.

This registry keeps visible labels and DOM values separate from the internal
machine tokens stored in server state and used by evaluators.
"""

from __future__ import annotations

from copy import deepcopy


def _group(prefix: str, rows: list[tuple[str, str]]) -> list[dict]:
    return [
        {
            "ui_option_id": f"{prefix}-{index:02d}",
            "token": token,
            "label": label,
        }
        for index, (token, label) in enumerate(rows, start=1)
    ]


OPTION_GROUPS: dict[str, list[dict]] = {
    "request_status": _group(
        "rq-status",
        [
            ("submitted", "Submitted"),
            ("pending_approval", "Pending approval"),
            ("approved", "Approved"),
            ("in_progress", "In progress"),
            ("fulfilled", "Fulfilled"),
            ("rejected", "Rejected"),
            ("cancelled", "Cancelled"),
            ("closed", "Closed"),
        ],
    ),
    "request_reason_code": _group(
        "rq-reason",
        [
            ("vendor_collaboration", "Vendor collaboration"),
            ("extend_existing_access", "Extend existing access"),
            ("role_change", "Role change"),
            ("dataset_analysis", "Dataset analysis"),
            ("design_review", "Design review"),
            ("new_project", "New project"),
            ("internship_project", "Internship project"),
            ("sales_operations", "Sales operations"),
            ("new_repository_access", "New repository access"),
            ("security_exception", "Security exception"),
            ("warranty_replacement", "Warranty replacement"),
            ("refresh_replacement", "Refresh replacement"),
            ("team_support", "Team support"),
            ("coverage", "Coverage"),
            ("token_replacement", "Token replacement"),
            ("access_restore", "Access restore"),
            ("asset_failure", "Asset failure"),
            ("new_dashboard_work", "New dashboard work"),
            ("team_expansion", "Team expansion"),
            ("knowledge_editing", "Knowledge editing"),
            ("os_rebuild", "OS rebuild"),
            ("security_cleanup", "Security cleanup"),
            ("standard_request", "Standard request"),
            ("legal_hold", "Legal hold"),
            ("payroll_reporting", "Payroll reporting"),
            ("office_move_transfer", "Office move transfer"),
            ("second_monitor_need", "Second monitor need"),
            ("endpoint_setup", "Endpoint setup"),
            ("monitor_setup", "Monitor setup"),
            ("mailbox_support", "Mailbox support"),
            ("access_adjustment", "Access adjustment"),
            ("reimage_recovery", "Reimage recovery"),
            ("relocation_transfer", "Relocation transfer"),
            ("new_equipment", "New equipment"),
        ],
    ),
    "request_resolution_code": _group(
        "rq-resolution",
        [
            ("approval_completed", "Approval completed"),
            ("access_granted", "Access granted"),
            ("extension_processed", "Extension processed"),
            ("fulfilled_from_stock", "Fulfilled from stock"),
            ("procurement_ordered", "Procurement ordered"),
            ("replacement_queued", "Replacement queued"),
            ("policy_rejected", "Policy rejected"),
            ("rerouted_to_owner", "Rerouted to service owner"),
            ("asset_transfer_scheduled", "Asset transfer scheduled"),
            ("reimage_scheduled", "Reimage scheduled"),
            ("already_fulfilled_elsewhere", "Already fulfilled elsewhere"),
        ],
    ),
    "approval_decision": _group(
        "apr-decision",
        [
            ("approve", "Approve"),
            ("reject", "Reject"),
        ],
    ),
    "approval_status": _group(
        "apr-status",
        [
            ("pending", "Pending"),
            ("approved", "Approved"),
            ("rejected", "Rejected"),
        ],
    ),
    "approval_reason_code": _group(
        "apr-reason",
        [
            ("policy_compliant", "Policy compliant"),
            ("missing_policy_fit", "Missing policy fit"),
            ("invalid_role_or_plan", "Role or plan mismatch"),
            ("needs_security_review", "Missing security review"),
            ("requires_owner_exception", "Missing owner exception"),
            ("cost_threshold_exceeded", "Above allowed spend threshold"),
            ("already_handled", "Already handled"),
            ("superseded_request", "Superseded by another request"),
        ],
    ),
    "incident_status": _group(
        "inc-status",
        [
            ("new", "New"),
            ("triaged", "Triaged"),
            ("in_progress", "In progress"),
            ("resolved", "Resolved"),
            ("closed", "Closed"),
        ],
    ),
    "incident_reason_code": _group(
        "inc-reason",
        [
            ("major_incident", "Major incident"),
            ("service_owner_routing", "Service owner routing"),
            ("maintenance_overlap", "Maintenance overlap"),
            ("duplicate_report", "Duplicate report"),
            ("network_instability", "Network instability"),
            ("identity_platform_issue", "Identity platform issue"),
            ("room_hardware_failure", "Room hardware failure"),
            ("auto_recovered", "Auto-recovered"),
        ],
    ),
    "incident_resolution_code": _group(
        "inc-resolution",
        [
            ("duplicate_linked", "Duplicate linked"),
            ("service_restart", "Service restarted"),
            ("network_change_applied", "Network change applied"),
            ("identity_cache_cleared", "Identity cache cleared"),
            ("awaiting_monitoring", "Awaiting monitoring"),
            ("vendor_replacement_started", "Vendor replacement started"),
            ("auto_recovery_confirmed", "Auto-recovery confirmed"),
        ],
    ),
    "brief_completion_code": _group(
        "brief-complete",
        [
            ("handled", "Handled"),
            ("already_resolved", "Already resolved"),
            ("no_action_needed", "No action needed"),
        ],
    ),
}


def options_for(group: str) -> list[dict]:
    return deepcopy(OPTION_GROUPS.get(group, []))


def option_for_ui_id(group: str, ui_option_id: str | None) -> dict | None:
    if not ui_option_id:
        return None
    return next((option for option in OPTION_GROUPS.get(group, []) if option["ui_option_id"] == ui_option_id), None)


def option_for_token(group: str, token: str | None) -> dict | None:
    if token is None:
        return None
    return next((option for option in OPTION_GROUPS.get(group, []) if option["token"] == token), None)


def token_for_ui_id(group: str, ui_option_id: str | None) -> str | None:
    option = option_for_ui_id(group, ui_option_id)
    return option["token"] if option else None


def label_for_token(group: str, token: str | None, fallback: str = "—") -> str:
    if token in (None, ""):
        return fallback
    option = option_for_token(group, token)
    return option["label"] if option else str(token).replace("_", " ").title()


def ui_id_for_token(group: str, token: str | None) -> str:
    option = option_for_token(group, token)
    return option["ui_option_id"] if option else ""


def allowed_options_for_tokens(group: str, tokens: list[str], *, label_overrides: dict[str, str] | None = None) -> list[dict]:
    overrides = label_overrides or {}
    options: list[dict] = []
    for token in tokens:
        option = option_for_token(group, token)
        if option is None:
            continue
        row = deepcopy(option)
        if token in overrides:
            row["label"] = overrides[token]
        options.append(row)
    return options
