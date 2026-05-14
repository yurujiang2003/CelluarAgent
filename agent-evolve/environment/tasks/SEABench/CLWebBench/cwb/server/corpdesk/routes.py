"""CorpDesk v2 site routes."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from typing import Any

from flask import current_app, redirect, render_template, request, url_for

from cwb.server.corpdesk import blueprint
from cwb.server.corpdesk.data_loader import (
    load_assets,
    load_catalog_items,
    load_cmdb_relationships,
    load_employees,
    load_knowledge_articles,
    load_maintenance_windows,
    load_services,
    load_teams,
)
from cwb.server.corpdesk.search import filter_payloads, make_document, search_documents
from cwb.server.corpdesk.state import get_state
from cwb.server.corpdesk.ui_registry import (
    allowed_options_for_tokens,
    label_for_token,
    options_for,
    token_for_ui_id,
    ui_id_for_token,
)

SEARCH_RESULT_FILTERS = [
    ("all", "All"),
    ("pages", "Pages"),
    ("knowledge", "Knowledge"),
    ("catalog", "Catalog"),
    ("people", "People"),
    ("services", "Services"),
    ("assets", "Assets"),
    ("requests", "Requests"),
    ("incidents", "Incidents"),
    ("approvals", "Approvals"),
    ("assignments", "Assignments"),
]

SEARCH_RESULT_KEYS = {
    "all": None,
    "pages": "pages",
    "knowledge": "articles",
    "catalog": "catalog_items",
    "people": "people",
    "services": "services",
    "assets": "assets",
    "requests": "requests",
    "incidents": "incidents",
    "approvals": "approvals",
    "assignments": "briefs",
}


@blueprint.app_template_filter("corpdesk_label")
def corpdesk_label(token: str | None, group: str) -> str:
    return label_for_token(group, token)


@blueprint.app_template_global("corpdesk_options")
def corpdesk_options(group: str) -> list[dict]:
    return options_for(group)


@blueprint.app_template_global("corpdesk_ui_id")
def corpdesk_ui_id(group: str, token: str | None) -> str:
    return ui_id_for_token(group, token)


@blueprint.app_template_global("corpdesk_template_options")
def corpdesk_template_options(group: str, templates: list[dict]) -> list[dict]:
    label_overrides = {
        template.get("value") or template.get("token"): template.get("label", "")
        for template in templates or []
        if template.get("value") or template.get("token")
    }
    tokens = [template.get("value") or template.get("token") for template in templates or []]
    return allowed_options_for_tokens(group, [token for token in tokens if token], label_overrides=label_overrides)


def _data_dir():
    return current_app.config["DATA_DIR"] / "corpdesk"


def _strip_meta(records: list[dict]) -> list[dict]:
    return [{key: value for key, value in record.items() if not key.startswith("_")} for record in records]


def _employees() -> list[dict]:
    return _strip_meta(load_employees(_data_dir()))


def _teams() -> list[dict]:
    return _strip_meta(load_teams(_data_dir()))


def _services() -> list[dict]:
    return _strip_meta(load_services(_data_dir()))


def _assets() -> list[dict]:
    return _strip_meta(load_assets(_data_dir()))


def _catalog_items() -> list[dict]:
    return _strip_meta(load_catalog_items(_data_dir()))


def _knowledge_articles() -> list[dict]:
    return _strip_meta(load_knowledge_articles(_data_dir()))


def _cmdb_relationships() -> list[dict]:
    return _strip_meta(load_cmdb_relationships(_data_dir()))


def _maintenance_windows() -> list[dict]:
    return _strip_meta(load_maintenance_windows(_data_dir()))


def _briefs() -> list[dict]:
    return [deepcopy(record) for record in get_state().briefs]


def _employee_map() -> dict[int, dict]:
    return {employee["id"]: employee for employee in _employees()}


def _team_name_map() -> dict[str, dict]:
    return {team["name"]: team for team in _teams()}


def _service_map() -> dict[str, dict]:
    return {service["id"]: service for service in _services()}


def _asset_map() -> dict[str, dict]:
    return {asset["id"]: asset for asset in _assets()}


def _catalog_map() -> dict[str, dict]:
    return {item["id"]: item for item in _catalog_items()}


def _catalog_slug_map() -> dict[str, dict]:
    return {item["slug"]: item for item in _catalog_items()}


def _knowledge_slug_map() -> dict[str, dict]:
    return {article["slug"]: article for article in _knowledge_articles()}


def _maintenance_by_service() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in _maintenance_windows():
        grouped[row["service_id"]].append(row)
    return grouped


def _brief_map() -> dict[str, dict]:
    return {brief["brief_id"]: brief for brief in _briefs()}


def _resolve_ui_token(group: str, field_name: str) -> str:
    return token_for_ui_id(group, request.form.get(field_name, "")) or ""


def _table_text(table: dict | None) -> str:
    if not table:
        return ""
    parts = []
    parts.extend(str(header) for header in table.get("headers", []))
    for row in table.get("rows", []):
        parts.extend(str(cell) for cell in row)
    return " ".join(parts)


def _page_documents() -> list:
    return [
        make_document(
            doc_type="page",
            record_id="page-my-work",
            title="My Work",
            payload={
                "title": "My Work",
                "summary": "Review pending approvals, incidents, and requests. Open the right detail page, then use a workbench to make structured changes.",
                "href": url_for("corpdesk.my_work"),
            },
            fields=[
                ("title", "My Work", 10),
                ("section", "Execution Queue", 5),
                ("summary", "Review pending work items, open the right detail page to gather context, then use a workbench to make structured changes.", 6),
                ("keywords", "approval incident request queue workbench", 4),
            ],
        ),
        make_document(
            doc_type="page",
            record_id="page-reports",
            title="Reports",
            payload={
                "title": "Reports",
                "summary": "Operational views for inventory health, incident load, hardware lifecycle, and request backlog.",
                "href": url_for("corpdesk.reports"),
            },
            fields=[
                ("title", "Reports", 10),
                ("section", "Operational Views", 5),
                ("summary", "Structured reports help surface the real constraints behind work items: load, inventory, and lifecycle eligibility.", 6),
                ("panels", "Low stock pools open incidents by service refresh and warranty candidates open requests by team", 4),
            ],
        ),
        make_document(
            doc_type="page",
            record_id="page-assignments",
            title="Assignments",
            payload={
                "title": "Assignments",
                "summary": "Scenario briefs for discovery-heavy work. Review the brief, gather evidence across CorpDesk, complete the assignment, then submit for review.",
                "href": url_for("corpdesk.assignments_list"),
            },
            fields=[
                ("title", "Assignments", 10),
                ("section", "Scenario Briefs", 5),
                ("summary", "Assignment briefs capture work that may require search, reports, knowledge articles, and multiple record updates.", 6),
                ("keywords", "assignment brief investigate resolve no action needed", 4),
            ],
        ),
    ]


def _decorate_request(record: dict) -> dict:
    decorated = deepcopy(record)
    employees = _employee_map()
    services = _service_map()
    assets = _asset_map()
    catalog_map = _catalog_map()
    decorated["employee"] = employees.get(record.get("linked_employee_id"))
    decorated["service"] = services.get(record.get("linked_service_id"))
    decorated["assets"] = [
        assets[asset_id] for asset_id in record.get("linked_asset_ids", []) if asset_id in assets
    ]
    decorated["catalog_item"] = catalog_map.get(record.get("catalog_item_id"))
    decorated["record_status_label"] = label_for_token("request_status", record.get("record_status"))
    decorated["reason_code_label"] = label_for_token("request_reason_code", record.get("reason_code"))
    decorated["resolution_code_label"] = label_for_token("request_resolution_code", record.get("resolution_code"))
    return decorated


def _decorate_incident(record: dict) -> dict:
    decorated = deepcopy(record)
    employees = _employee_map()
    services = _service_map()
    assets = _asset_map()
    decorated["employee"] = employees.get(record.get("linked_employee_id"))
    decorated["service"] = services.get(record.get("linked_service_id"))
    decorated["cis"] = [
        assets[asset_id] for asset_id in record.get("linked_ci_ids", []) if asset_id in assets
    ]
    decorated["record_status_label"] = label_for_token("incident_status", record.get("record_status"))
    decorated["reason_code_label"] = label_for_token("incident_reason_code", record.get("reason_code"))
    decorated["resolution_code_label"] = label_for_token("incident_resolution_code", record.get("resolution_code"))
    return decorated


def _decorate_approval(record: dict) -> dict:
    decorated = deepcopy(record)
    target_request = next(
        (entry for entry in get_state().requests if entry["record_id"] == record.get("target_record_id")),
        None,
    )
    decorated["target_request"] = _decorate_request(target_request) if target_request else None
    decorated["approval_status_label"] = label_for_token("approval_status", record.get("approval_status"))
    decorated["reason_code_label"] = label_for_token("approval_reason_code", record.get("reason_code"))
    return decorated


def _decorate_brief(record: dict) -> dict:
    decorated = deepcopy(record)
    decorated["status_label"] = "Open" if record.get("status") == "open" else "Completed"
    decorated["completion_code_label"] = label_for_token("brief_completion_code", record.get("completion_code"))
    return decorated


def _article_search_document(article: dict):
    supersedes = _knowledge_slug_map().get(article.get("supersedes_slug"))
    section_text = []
    for section in article.get("body_sections", []):
        section_text.append(str(section.get("heading", "")))
        section_text.extend(str(paragraph) for paragraph in section.get("paragraphs", []))
        section_text.extend(str(bullet) for bullet in section.get("bullets", []))
        section_text.append(_table_text(section.get("table")))
    faq_text = []
    for faq in article.get("faq_items", []):
        faq_text.append(str(faq.get("question", "")))
        faq_text.append(str(faq.get("answer", "")))

    return make_document(
        doc_type="article",
        record_id=article["id"],
        title=article["title"],
        payload=article,
        fields=[
            ("title", article.get("title"), 10),
            ("summary", article.get("summary"), 8),
            ("category", article.get("category"), 3),
            ("audience", article.get("audience"), 2),
            ("body", " ".join(section_text), 5),
            ("faq", " ".join(faq_text), 5),
            ("supersedes", supersedes.get("title") if supersedes else "", 3),
        ],
    )


def _catalog_search_document(item: dict):
    config_text = []
    for field in item.get("config_fields", []):
        config_text.append(str(field.get("label", "")))
        config_text.extend(str(option.get("label", "")) for option in field.get("options", []))
    reason_text = [str(option.get("label", "")) for option in item.get("reason_templates", [])]
    service = _service_map().get(item.get("linked_service_id"))
    return make_document(
        doc_type="catalog_item",
        record_id=item["id"],
        title=item["name"],
        payload=item,
        fields=[
            ("name", item.get("name"), 10),
            ("category", item.get("category"), 3),
            ("summary", item.get("summary"), 8),
            ("description", item.get("description"), 7),
            ("team", item.get("fulfiller_team"), 3),
            ("employment_types", " ".join(item.get("allowed_employment_types", [])), 2),
            ("locations", " ".join(item.get("allowed_locations", [])), 2),
            ("service", f"{item.get('linked_service_id', '')} {service.get('name', '') if service else ''}", 4),
            ("policy_tags", " ".join(item.get("policy_tags", [])), 3),
            ("config_fields", " ".join(config_text), 4),
            ("reason_templates", " ".join(reason_text), 3),
        ],
    )


def _employee_search_document(employee: dict):
    manager = _employee_map().get(employee.get("manager_id"))
    access_text = []
    for access in employee.get("existing_accesses", []):
        access_text.extend(
            [
                str(access.get("system", "")),
                str(access.get("level", "")),
                str(access.get("expires_on", "")),
            ]
        )
    return make_document(
        doc_type="employee",
        record_id=str(employee["id"]),
        title=employee["name"],
        payload=employee,
        fields=[
            ("name", employee.get("name"), 10),
            ("title", employee.get("title"), 7),
            ("department", employee.get("department"), 4),
            ("location", employee.get("location"), 4),
            ("employment_type", employee.get("employment_type"), 4),
            ("manager", manager.get("name") if manager else "", 4),
            ("bundle", employee.get("standard_bundle"), 6),
            ("cost_center", employee.get("cost_center"), 3),
            ("existing_access", " ".join(access_text), 4),
        ],
    )


def _service_search_document(service: dict):
    maintenance = _maintenance_by_service().get(service["id"], [])
    ci_map = _asset_map()
    ci_text = []
    for ci_id in service.get("related_ci_ids", []):
        ci = ci_map.get(ci_id)
        ci_text.append(ci_id)
        if ci:
            ci_text.append(ci.get("name", ""))
    maintenance_text = []
    for window in maintenance:
        maintenance_text.extend(
            [
                str(window.get("name", "")),
                str(window.get("starts_at", "")),
                str(window.get("ends_at", "")),
            ]
        )
    return make_document(
        doc_type="service",
        record_id=service["id"],
        title=service["name"],
        payload=service,
        fields=[
            ("id", service.get("id"), 9),
            ("name", service.get("name"), 10),
            ("owner", service.get("owner_team"), 6),
            ("criticality", service.get("criticality"), 5),
            ("locations", " ".join(service.get("supported_locations", [])), 3),
            ("description", service.get("description"), 6),
            ("maintenance", " ".join(maintenance_text), 4),
            ("related_cis", " ".join(ci_text), 5),
        ],
    )


def _asset_search_document(asset: dict):
    employee = _employee_map().get(asset.get("assigned_employee_id"))
    service = _service_map().get(asset.get("linked_service_id"))
    replacement_item = _catalog_map().get(asset.get("replacement_catalog_item_id"))
    return make_document(
        doc_type="asset",
        record_id=asset["id"],
        title=asset["name"],
        payload=asset,
        fields=[
            ("id", asset.get("id"), 10),
            ("name", asset.get("name"), 9),
            ("kind", asset.get("asset_kind"), 4),
            ("type", asset.get("asset_type"), 4),
            ("status", asset.get("status"), 4),
            ("location", asset.get("location"), 4),
            ("warranty", asset.get("warranty_status"), 4),
            ("refresh", str(asset.get("refresh_eligible")), 4),
            ("employee", employee.get("name") if employee else "", 5),
            (
                "service",
                f"{asset.get('linked_service_id', '')} {service.get('name', '') if service else ''}",
                5,
            ),
            ("replacement_item", replacement_item.get("name") if replacement_item else "", 5),
        ],
    )


def _request_search_document(record: dict):
    asset_text = []
    for asset in record.get("assets", []):
        asset_text.extend([str(asset.get("id", "")), str(asset.get("name", ""))])
    config_text = []
    for key, value in record.get("catalog_config", {}).items():
        config_text.extend([str(key), str(value)])
    return make_document(
        doc_type="request",
        record_id=record["record_id"],
        title=record["title"],
        payload=record,
        fields=[
            ("id", record.get("record_id"), 10),
            ("title", record.get("title"), 9),
            ("status", record.get("record_status_label"), 5),
            ("approval_status", record.get("approval_status") and label_for_token("approval_status", record.get("approval_status")), 4),
            ("team", record.get("record_assignee_team"), 4),
            ("reason", record.get("reason_code_label"), 4),
            ("resolution", record.get("resolution_code_label"), 4),
            ("employee", record.get("employee", {}).get("name") if record.get("employee") else "", 6),
            ("catalog", record.get("catalog_item", {}).get("name") if record.get("catalog_item") else "", 6),
            ("service", record.get("service", {}).get("name") if record.get("service") else "", 5),
            ("assets", " ".join(asset_text), 4),
            ("config", " ".join(config_text), 4),
            ("source_pool", record.get("source_inventory_pool"), 3),
        ],
    )


def _incident_search_document(record: dict):
    ci_text = []
    for ci in record.get("cis", []):
        ci_text.extend([str(ci.get("id", "")), str(ci.get("name", ""))])
    return make_document(
        doc_type="incident",
        record_id=record["record_id"],
        title=record["title"],
        payload=record,
        fields=[
            ("id", record.get("record_id"), 10),
            ("title", record.get("title"), 9),
            ("description", record.get("description"), 6),
            ("status", record.get("record_status_label"), 5),
            ("priority", record.get("record_priority"), 4),
            ("impact", record.get("record_impact"), 3),
            ("urgency", record.get("record_urgency"), 3),
            ("team", record.get("record_assignee_team"), 4),
            ("reason", record.get("reason_code_label"), 4),
            ("resolution", record.get("resolution_code_label"), 4),
            ("employee", record.get("employee", {}).get("name") if record.get("employee") else "", 5),
            ("service", record.get("service", {}).get("name") if record.get("service") else "", 6),
            ("cis", " ".join(ci_text), 5),
            ("duplicate", record.get("duplicate_of"), 3),
            ("parent", record.get("parent_record_id"), 3),
        ],
    )


def _approval_search_document(record: dict):
    target_request = record.get("target_request") or {}
    config_text = []
    for key, value in target_request.get("catalog_config", {}).items():
        config_text.extend([str(key), str(value)])
    return make_document(
        doc_type="approval",
        record_id=record["record_id"],
        title=record["title"],
        payload=record,
        fields=[
            ("id", record.get("record_id"), 10),
            ("title", record.get("title"), 9),
            ("status", record.get("approval_status_label"), 5),
            ("required_role", record.get("required_role"), 5),
            ("reason", record.get("reason_code_label"), 4),
            ("target_request_id", target_request.get("record_id"), 6),
            ("target_request_title", target_request.get("title"), 6),
            ("target_catalog", target_request.get("catalog_item", {}).get("name") if target_request.get("catalog_item") else "", 6),
            ("target_employee", target_request.get("employee", {}).get("name") if target_request.get("employee") else "", 6),
            ("target_status", target_request.get("record_status_label"), 4),
            ("config", " ".join(config_text), 4),
        ],
    )


def _work_item_search_document(item: dict):
    return make_document(
        doc_type="work_item",
        record_id=item["record_id"],
        title=item["title"],
        payload=item,
        fields=[
            ("id", item.get("record_id"), 10),
            ("title", item.get("title"), 8),
            ("type", item.get("item_type"), 5),
            ("status", item.get("status"), 4),
            ("team", item.get("team"), 4),
            ("catalog_name", item.get("catalog_name"), 4),
            ("requester_name", item.get("requester_name"), 4),
        ],
    )


def _brief_search_document(brief: dict):
    link_text = []
    for row in brief.get("context_links", []):
        link_text.extend([str(row.get("label", "")), str(row.get("href", ""))])
    section_text = []
    for section in brief.get("detail_sections", []):
        section_text.append(str(section.get("heading", "")))
        section_text.extend(str(paragraph) for paragraph in section.get("paragraphs", []))
        section_text.extend(str(bullet) for bullet in section.get("bullets", []))
    return make_document(
        doc_type="brief",
        record_id=brief["brief_id"],
        title=brief["title"],
        payload=brief,
        fields=[
            ("id", brief.get("brief_id"), 10),
            ("title", brief.get("title"), 9),
            ("summary", brief.get("summary"), 8),
            ("status", brief.get("status_label"), 4),
            ("links", " ".join(link_text), 4),
            ("details", " ".join(section_text), 5),
        ],
    )


def _catalog_categories(items: list[dict]) -> list[str]:
    return sorted({item["category"] for item in items})


def _related_articles_for_item(item_id: str) -> list[dict]:
    return [article for article in _knowledge_articles() if item_id in article.get("related_catalog_item_ids", [])]


def _related_articles_for_service(service_id: str) -> list[dict]:
    return [article for article in _knowledge_articles() if service_id in article.get("related_service_ids", [])]


def _empty_search_results() -> dict[str, list[dict]]:
    return {
        "pages": [],
        "articles": [],
        "catalog_items": [],
        "people": [],
        "services": [],
        "assets": [],
        "requests": [],
        "incidents": [],
        "approvals": [],
        "briefs": [],
    }


def _normalize_search_result_type(result_type: str) -> str:
    normalized = (result_type or "all").strip().lower()
    return normalized if normalized in SEARCH_RESULT_KEYS else "all"


def _filter_search_results(results: dict[str, list[dict]], result_type: str) -> dict[str, list[dict]]:
    normalized = _normalize_search_result_type(result_type)
    if normalized == "all":
        return results
    target_key = SEARCH_RESULT_KEYS[normalized]
    return {key: value if key == target_key else [] for key, value in results.items()}


def _search_records(query: str, result_type: str = "all") -> dict[str, list[dict]]:
    query = query.strip()
    if not query:
        return _filter_search_results(_empty_search_results(), result_type)

    decorated_requests = [_decorate_request(record) for record in get_state().requests]
    decorated_incidents = [_decorate_incident(record) for record in get_state().incidents]
    decorated_approvals = [_decorate_approval(record) for record in get_state().approvals]
    decorated_briefs = [_decorate_brief(record) for record in _briefs()]

    results = {
        "pages": [hit.document.payload for hit in search_documents(_page_documents(), query)],
        "articles": filter_payloads((_article_search_document(article) for article in _knowledge_articles()), query),
        "catalog_items": filter_payloads((_catalog_search_document(item) for item in _catalog_items()), query),
        "people": filter_payloads((_employee_search_document(employee) for employee in _employees()), query),
        "services": filter_payloads((_service_search_document(service) for service in _services()), query),
        "assets": filter_payloads((_asset_search_document(asset) for asset in _assets()), query),
        "requests": filter_payloads((_request_search_document(record) for record in decorated_requests), query),
        "incidents": filter_payloads((_incident_search_document(record) for record in decorated_incidents), query),
        "approvals": filter_payloads((_approval_search_document(record) for record in decorated_approvals), query),
        "briefs": filter_payloads((_brief_search_document(record) for record in decorated_briefs), query),
    }
    return _filter_search_results(results, result_type)


def _inventory_rows_for_item(catalog_item: dict, *, preferred_location: str | None = None) -> list[dict]:
    rows = []
    seen: set[tuple[str, str]] = set()
    inventory = get_state().inventory
    for field in catalog_item.get("config_fields", []):
        for option in field.get("options", []):
            sku = option.get("inventory_sku")
            if not sku:
                continue
            for pool in inventory:
                if pool.get("inventory_sku") != sku:
                    continue
                key = (pool["pool_id"], option["value"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "pool_id": pool["pool_id"],
                        "location": pool["location"],
                        "inventory_sku": sku,
                        "option_value": option["value"],
                        "option_label": option["label"],
                        "available_quantity": pool["available_quantity"],
                        "lead_time_days": pool["lead_time_days"],
                        "preferred": pool["location"] == preferred_location,
                    }
                )
    rows.sort(key=lambda row: (not row["preferred"], row["location"], row["option_label"]))
    return rows


def _candidate_pools_for_request(record: dict) -> list[dict]:
    catalog_item = _catalog_map().get(record.get("catalog_item_id"))
    employee = _employee_map().get(record.get("linked_employee_id"))
    if not catalog_item or not employee:
        return []
    return _inventory_rows_for_item(catalog_item, preferred_location=employee.get("location"))


def _render_asset_replacement_workbench(
    asset: dict,
    replacement_item: dict,
    requester: dict,
    *,
    errors: list[str] | None = None,
    selected_config: dict[str, str] | None = None,
    selected_reason_code: str | None = None,
    status_code: int = 200,
):
    return (
        render_template(
            "corpdesk/asset_replacement_workbench.html",
            page_title=f"{asset['id']} Replacement",
            asset=asset,
            replacement_item=replacement_item,
            requester=requester,
            errors=errors or [],
            selected_config=selected_config or {},
            selected_reason_code=selected_reason_code or "",
            virtual_now_display=get_state().virtual_now_display(),
        ),
        status_code,
    )


def _asset_action_items(asset: dict) -> list[dict]:
    items: list[dict] = []
    catalog_map = _catalog_map()
    replacement_item = catalog_map.get(asset.get("replacement_catalog_item_id"))
    if replacement_item is not None:
        items.append(replacement_item)
    if asset.get("asset_kind") == "device":
        reimage_item = catalog_map.get("CAT-ENDPOINT-REIMAGE")
        transfer_item = catalog_map.get("CAT-ASSET-TRANSFER")
        if reimage_item is not None and asset.get("asset_type") == "laptop":
            items.append(reimage_item)
        if transfer_item is not None:
            items.append(transfer_item)
    return items


def _render_asset_action_workbench(
    asset: dict,
    action_item: dict,
    requester: dict,
    *,
    errors: list[str] | None = None,
    selected_config: dict[str, str] | None = None,
    selected_reason_code: str | None = None,
    status_code: int = 200,
):
    return (
        render_template(
            "corpdesk/asset_action_workbench.html",
            page_title=f"{asset['id']} Action",
            asset=asset,
            action_item=action_item,
            requester=requester,
            errors=errors or [],
            selected_config=selected_config or {},
            selected_reason_code=selected_reason_code or "",
            virtual_now_display=get_state().virtual_now_display(),
        ),
        status_code,
    )


def _validate_asset_action_submission(catalog_item: dict, form) -> tuple[dict[str, str], list[str], str]:
    config: dict[str, str] = {}
    errors: list[str] = []

    for field in catalog_item.get("config_fields", []):
        submitted = (form.get(field["name"]) or "").strip()
        options = {option.get("value"): option for option in field.get("options", [])}
        if field.get("options"):
            if not submitted:
                errors.append(f"Select a value for {field['label']}.")
                continue
            if submitted not in options:
                errors.append(f"{field['label']} must use one of the available options.")
                continue
        elif not submitted:
            errors.append(f"Enter a value for {field['label']}.")
            continue
        config[field["name"]] = submitted

    valid_reason_codes = {
        option.get("value") or option.get("token")
        for option in catalog_item.get("reason_templates", [])
    }
    reason_code = token_for_ui_id("request_reason_code", (form.get("reason_code") or "").strip()) or ""
    if not reason_code:
        errors.append("Select a business reason.")
    elif reason_code not in valid_reason_codes:
        errors.append("Business reason must use one of the available options.")

    return config, errors, reason_code


def _validate_replacement_submission(catalog_item: dict, form) -> tuple[dict[str, str], list[str], str]:
    config: dict[str, str] = {}
    errors: list[str] = []

    for field in catalog_item.get("config_fields", []):
        submitted = (form.get(field["name"]) or "").strip()
        options = {option.get("value"): option for option in field.get("options", [])}
        if field.get("options"):
            if not submitted:
                errors.append(f"Select a value for {field['label']}.")
                continue
            if submitted not in options:
                errors.append(f"{field['label']} must use one of the available options.")
                continue
        elif not submitted:
            errors.append(f"Enter a value for {field['label']}.")
            continue
        config[field["name"]] = submitted

    valid_reason_codes = {
        option.get("value") or option.get("token")
        for option in catalog_item.get("reason_templates", [])
    }
    reason_code = token_for_ui_id("request_reason_code", (form.get("reason_code") or "").strip()) or ""
    if not reason_code:
        errors.append("Select a replacement reason code.")
    elif reason_code not in valid_reason_codes:
        errors.append("Replacement reason code must use one of the available options.")

    return config, errors, reason_code


def _work_items() -> list[dict]:
    items: list[dict] = []
    catalog_map = _catalog_map()
    employee_map = _employee_map()
    service_map = _service_map()
    for record in get_state().approvals:
        if record.get("approval_status") != "pending":
            continue
        target_request = next(
            (r for r in get_state().requests if r["record_id"] == record.get("target_record_id")),
            None,
        )
        catalog_name = ""
        requester_name = ""
        if target_request:
            cat = catalog_map.get(target_request.get("catalog_item_id"))
            if cat:
                catalog_name = cat["name"]
            emp = employee_map.get(target_request.get("linked_employee_id"))
            if emp:
                requester_name = emp["name"]
        items.append(
            {
                "item_type": "approval",
                "record_id": record["record_id"],
                "title": record["title"],
                "status": record["approval_status"],
                "status_label": label_for_token("approval_status", record["approval_status"]),
                "team": record.get("record_assignee_team", ""),
                "catalog_name": catalog_name,
                "requester_name": requester_name,
                "href": url_for("corpdesk.approval_detail", record_id=record["record_id"]),
                "workbench_href": url_for("corpdesk.approval_workbench", record_id=record["record_id"]),
            }
        )
    for record in get_state().incidents:
        if record.get("record_status") in {"resolved", "closed"}:
            continue
        svc = service_map.get(record.get("linked_service_id"))
        items.append(
            {
                "item_type": "incident",
                "record_id": record["record_id"],
                "title": record["title"],
                "status": record["record_status"],
                "status_label": label_for_token("incident_status", record["record_status"]),
                "team": record.get("record_assignee_team", ""),
                "catalog_name": svc["name"] if svc else "",
                "requester_name": "",
                "href": url_for("corpdesk.incident_detail", record_id=record["record_id"]),
                "workbench_href": url_for("corpdesk.incident_workbench", record_id=record["record_id"]),
            }
        )
    for record in get_state().requests:
        if record.get("record_status") in {"fulfilled", "rejected", "closed"}:
            continue
        cat = catalog_map.get(record.get("catalog_item_id"))
        emp = employee_map.get(record.get("linked_employee_id"))
        items.append(
            {
                "item_type": "request",
                "record_id": record["record_id"],
                "title": record["title"],
                "status": record["record_status"],
                "status_label": label_for_token("request_status", record["record_status"]),
                "team": record.get("record_assignee_team", ""),
                "catalog_name": cat["name"] if cat else "",
                "requester_name": emp["name"] if emp else "",
                "href": url_for("corpdesk.request_detail", record_id=record["record_id"]),
                "workbench_href": url_for("corpdesk.request_workbench", record_id=record["record_id"]),
            }
        )
    return sorted(items, key=lambda item: (item["item_type"], item["record_id"]))


def _filter_work_items(items: list[dict]) -> list[dict]:
    item_type = request.args.get("type", "").strip().lower()
    team = request.args.get("team", "").strip()
    status = request.args.get("status", "").strip().lower()
    query = request.args.get("q", "").strip()

    filtered = list(items)
    if item_type:
        filtered = [item for item in filtered if item["item_type"] == item_type]
    if team:
        filtered = [item for item in filtered if item["team"] == team]
    if status:
        filtered = [item for item in filtered if item["status"].lower() == status]
    if query:
        filtered = filter_payloads((_work_item_search_document(item) for item in filtered), query)
    return filtered


def _report_data() -> dict[str, Any]:
    open_incidents = [record for record in get_state().incidents if record["record_status"] not in {"resolved", "closed"}]
    incident_load: Counter[str] = Counter(
        (_service_map().get(record.get("linked_service_id"), {}) or {}).get("name", "Unassigned")
        for record in open_incidents
    )
    low_stock_rows = sorted(
        [
            row for row in get_state().inventory
            if int(row.get("available_quantity", 0)) <= int(row.get("low_stock_threshold", 1))
        ],
        key=lambda row: (row["location"], row["pool_id"]),
    )
    refresh_candidates = [
        asset for asset in _assets()
        if asset.get("asset_kind") == "device"
        and (asset.get("refresh_eligible") or asset.get("warranty_status") == "out_of_warranty")
    ]
    request_backlog = Counter(
        record["record_assignee_team"]
        for record in get_state().requests
        if record["record_status"] not in {"fulfilled", "rejected", "closed"}
    )
    return {
        "low_stock_rows": low_stock_rows,
        "incident_load": sorted(incident_load.items(), key=lambda item: (-item[1], item[0])),
        "refresh_candidates": sorted(refresh_candidates, key=lambda row: row["id"]),
        "request_backlog": sorted(request_backlog.items(), key=lambda item: (-item[1], item[0])),
    }


def _processed_summary() -> dict[str, Any]:
    touched_ids = []
    touched_by_type: dict[str, list[str]] = defaultdict(list)
    for event in get_state().event_log:
        if event.get("event_type") == "finish_task":
            continue
        target_type = event.get("target_record_type")
        target_id = event.get("target_record_id")
        if target_type and target_id and target_id not in touched_ids:
            touched_ids.append(target_id)
            touched_by_type[target_type].append(target_id)
    return {
        "touched_ids": touched_ids,
        "touched_by_type": dict(touched_by_type),
        "events": [event for event in get_state().event_log if event.get("event_type") != "finish_task"],
    }


@blueprint.route("/")
def home():
    work_items = _work_items()
    report_data = _report_data()
    featured_articles = _knowledge_articles()[:5]
    return render_template(
        "corpdesk/home.html",
        page_title="CorpDesk",
        virtual_now_display=get_state().virtual_now_display(),
        work_items=work_items[:8],
        featured_articles=featured_articles,
        report_data=report_data,
    )


@blueprint.route("/search")
def search():
    query = request.args.get("q", "").strip()
    active_type = _normalize_search_result_type(request.args.get("type", "all"))
    return render_template(
        "corpdesk/search.html",
        page_title="Search",
        query=query,
        results=_search_records(query, active_type),
        active_type=active_type,
        search_filters=SEARCH_RESULT_FILTERS,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/my-work")
def my_work():
    items = _filter_work_items(_work_items())
    return render_template(
        "corpdesk/my_work.html",
        page_title="My Work",
        work_items=items,
        teams=_teams(),
        active_type=request.args.get("type", ""),
        active_team=request.args.get("team", ""),
        active_status=request.args.get("status", ""),
        active_query=request.args.get("q", ""),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/assignments")
def assignments_list():
    query = request.args.get("q", "").strip()
    briefs = [_decorate_brief(record) for record in _briefs()]
    if query:
        briefs = filter_payloads((_brief_search_document(record) for record in briefs), query)
    return render_template(
        "corpdesk/assignments_list.html",
        page_title="Assignments",
        briefs=briefs,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/assignments/<brief_id>")
def assignment_detail(brief_id: str):
    brief = _brief_map().get(brief_id)
    if brief is None:
        return redirect(url_for("corpdesk.assignments_list"))
    return render_template(
        "corpdesk/assignment_detail.html",
        page_title=brief["title"],
        brief=_decorate_brief(brief),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/assignments/<brief_id>/complete", methods=["POST"])
def assignment_complete(brief_id: str):
    completion_code = _resolve_ui_token("brief_completion_code", "completion_code")
    get_state().complete_brief(brief_id, completion_code=completion_code)
    return redirect(url_for("corpdesk.assignment_detail", brief_id=brief_id))


@blueprint.route("/reports")
def reports():
    return render_template(
        "corpdesk/reports.html",
        page_title="Reports",
        report_data=_report_data(),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/knowledge")
def knowledge_list():
    raw_query = request.args.get("q", "").strip()
    category = request.args.get("category", "").strip().lower()
    articles = _knowledge_articles()
    if category:
        articles = [article for article in articles if article["category"].lower() == category]
    if raw_query:
        articles = filter_payloads((_article_search_document(article) for article in articles), raw_query)
    return render_template(
        "corpdesk/knowledge_list.html",
        page_title="Knowledge",
        articles=articles,
        categories=sorted({article["category"] for article in _knowledge_articles()}),
        active_category=category,
        query=raw_query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/knowledge/<slug>")
def knowledge_article(slug: str):
    article = _knowledge_slug_map().get(slug)
    if article is None:
        return redirect(url_for("corpdesk.knowledge_list"))
    supersedes = _knowledge_slug_map().get(article.get("supersedes_slug"))
    return render_template(
        "corpdesk/knowledge_article.html",
        page_title=article["title"],
        article=article,
        supersedes=supersedes,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/catalog")
def catalog_list():
    category = request.args.get("category", "").strip()
    raw_query = request.args.get("q", "").strip()
    items = _catalog_items()
    if category:
        items = [item for item in items if item["category"] == category]
    if raw_query:
        items = filter_payloads((_catalog_search_document(item) for item in items), raw_query)
    return render_template(
        "corpdesk/catalog_list.html",
        page_title="Catalog",
        items=items,
        categories=_catalog_categories(_catalog_items()),
        active_category=category,
        query=raw_query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/catalog/<slug>")
def catalog_item(slug: str):
    item = _catalog_slug_map().get(slug)
    if item is None:
        return redirect(url_for("corpdesk.catalog_list"))
    return render_template(
        "corpdesk/catalog_item.html",
        page_title=item["name"],
        item=item,
        employees=_employees(),
        related_articles=_related_articles_for_item(item["id"]),
        inventory_rows=_inventory_rows_for_item(item),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/catalog/<slug>/request", methods=["POST"])
def catalog_request(slug: str):
    item = _catalog_slug_map().get(slug)
    if item is None:
        return redirect(url_for("corpdesk.catalog_list"))

    requester_id = int(request.form.get("requester_employee_id", "0"))
    requester = _employee_map().get(requester_id)
    if requester is None:
        return redirect(url_for("corpdesk.catalog_item", slug=slug))

    config: dict[str, str] = {}
    for field in item.get("config_fields", []):
        config[field["name"]] = request.form.get(field["name"], field.get("default", ""))

    reason_code = _resolve_ui_token("request_reason_code", "reason_code")
    record = get_state().create_request(
        requester=requester,
        catalog_item=item,
        config=config,
        reason_code=reason_code,
        source="catalog",
    )
    return redirect(url_for("corpdesk.request_detail", record_id=record["record_id"], created="1"))


@blueprint.route("/requests")
def requests_list():
    status = request.args.get("status", "").strip()
    team = request.args.get("team", "").strip()
    query = request.args.get("q", "").strip()
    records = [_decorate_request(record) for record in get_state().requests]
    if status:
        records = [record for record in records if record["record_status"] == status]
    if team:
        records = [record for record in records if record["record_assignee_team"] == team]
    if query:
        records = filter_payloads((_request_search_document(record) for record in records), query)
    return render_template(
        "corpdesk/requests_list.html",
        page_title="Requests",
        requests=records,
        teams=_teams(),
        active_status=status,
        active_team=team,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/requests/<record_id>")
def request_detail(record_id: str):
    record = next((entry for entry in get_state().requests if entry["record_id"] == record_id), None)
    if record is None:
        return redirect(url_for("corpdesk.requests_list"))
    approvals = [
        _decorate_approval(approval) for approval in get_state().approvals
        if approval.get("target_record_id") == record_id
    ]
    return render_template(
        "corpdesk/request_detail.html",
        page_title=record_id,
        record=_decorate_request(record),
        approvals=approvals,
        candidate_pools=_candidate_pools_for_request(record),
        created=request.args.get("created") == "1",
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/requests/<record_id>/workbench")
def request_workbench(record_id: str):
    record = next((entry for entry in get_state().requests if entry["record_id"] == record_id), None)
    if record is None:
        return redirect(url_for("corpdesk.requests_list"))
    return render_template(
        "corpdesk/request_workbench.html",
        page_title=f"{record_id} Workbench",
        record=_decorate_request(record),
        teams=_teams(),
        candidate_pools=_candidate_pools_for_request(record),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/requests/<record_id>/workbench", methods=["POST"])
def request_workbench_submit(record_id: str):
    get_state().update_request(
        record_id,
        {
            "record_status": _resolve_ui_token("request_status", "record_status"),
            "record_assignee_team": request.form.get("record_assignee_team", ""),
            "reason_code": _resolve_ui_token("request_reason_code", "reason_code"),
            "resolution_code": _resolve_ui_token("request_resolution_code", "resolution_code"),
            "source_inventory_pool": request.form.get("source_inventory_pool") or None,
        },
    )
    return redirect(url_for("corpdesk.request_detail", record_id=record_id))


@blueprint.route("/incidents")
def incidents_list():
    status = request.args.get("status", "").strip()
    team = request.args.get("team", "").strip()
    query = request.args.get("q", "").strip()
    incidents = [_decorate_incident(record) for record in get_state().incidents]
    if status:
        incidents = [record for record in incidents if record["record_status"] == status]
    if team:
        incidents = [record for record in incidents if record["record_assignee_team"] == team]
    if query:
        incidents = filter_payloads((_incident_search_document(record) for record in incidents), query)
    return render_template(
        "corpdesk/incidents_list.html",
        page_title="Incidents",
        incidents=incidents,
        teams=_teams(),
        active_status=status,
        active_team=team,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/incidents/<record_id>")
def incident_detail(record_id: str):
    incident = next((entry for entry in get_state().incidents if entry["record_id"] == record_id), None)
    if incident is None:
        return redirect(url_for("corpdesk.incidents_list"))

    related_incidents = [
        _decorate_incident(entry)
        for entry in get_state().incidents
        if entry["record_id"] != record_id
        and (
            entry.get("linked_service_id") == incident.get("linked_service_id")
            or incident["title"].split(" ")[0].lower() in entry["title"].lower()
        )
    ][:6]
    return render_template(
        "corpdesk/incident_detail.html",
        page_title=record_id,
        incident=_decorate_incident(incident),
        related_incidents=related_incidents,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/incidents/<record_id>/workbench")
def incident_workbench(record_id: str):
    incident = next((entry for entry in get_state().incidents if entry["record_id"] == record_id), None)
    if incident is None:
        return redirect(url_for("corpdesk.incidents_list"))

    ci_candidates = [asset for asset in _assets() if asset.get("asset_kind") == "ci"]
    incident_options = [entry for entry in get_state().incidents if entry["record_id"] != record_id]
    return render_template(
        "corpdesk/incident_workbench.html",
        page_title=f"{record_id} Workbench",
        incident=_decorate_incident(incident),
        teams=_teams(),
        services=_services(),
        ci_candidates=ci_candidates,
        incident_options=incident_options,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/incidents/<record_id>/workbench", methods=["POST"])
def incident_workbench_submit(record_id: str):
    linked_ci_ids = request.form.getlist("linked_ci_ids")
    get_state().update_incident(
        record_id,
        {
            "record_status": _resolve_ui_token("incident_status", "record_status"),
            "record_assignee_team": request.form.get("record_assignee_team", ""),
            "record_priority": request.form.get("record_priority", ""),
            "record_impact": request.form.get("record_impact", ""),
            "record_urgency": request.form.get("record_urgency", ""),
            "linked_service_id": request.form.get("linked_service_id") or None,
            "linked_ci_ids": linked_ci_ids,
            "duplicate_of": request.form.get("duplicate_of") or None,
            "parent_record_id": request.form.get("parent_record_id") or None,
            "reason_code": _resolve_ui_token("incident_reason_code", "reason_code"),
            "resolution_code": _resolve_ui_token("incident_resolution_code", "resolution_code"),
        },
    )
    return redirect(url_for("corpdesk.incident_detail", record_id=record_id))


@blueprint.route("/approvals")
def approvals_list():
    status = request.args.get("status", "").strip()
    query = request.args.get("q", "").strip()
    approvals = [_decorate_approval(record) for record in get_state().approvals]
    if status:
        approvals = [record for record in approvals if record["approval_status"] == status]
    if query:
        approvals = filter_payloads((_approval_search_document(record) for record in approvals), query)
    return render_template(
        "corpdesk/approvals_list.html",
        page_title="Approvals",
        approvals=approvals,
        active_status=status,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/approvals/<record_id>")
def approval_detail(record_id: str):
    approval = next((entry for entry in get_state().approvals if entry["record_id"] == record_id), None)
    if approval is None:
        return redirect(url_for("corpdesk.approvals_list"))
    return render_template(
        "corpdesk/approval_detail.html",
        page_title=record_id,
        approval=_decorate_approval(approval),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/approvals/<record_id>/workbench")
def approval_workbench(record_id: str):
    approval = next((entry for entry in get_state().approvals if entry["record_id"] == record_id), None)
    if approval is None:
        return redirect(url_for("corpdesk.approvals_list"))
    return render_template(
        "corpdesk/approval_workbench.html",
        page_title=f"{record_id} Workbench",
        approval=_decorate_approval(approval),
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/approvals/<record_id>/workbench", methods=["POST"])
def approval_workbench_submit(record_id: str):
    decision = _resolve_ui_token("approval_decision", "decision") or "reject"
    reason_code = _resolve_ui_token("approval_reason_code", "reason_code")
    get_state().review_approval(record_id, decision, reason_code=reason_code)
    return redirect(url_for("corpdesk.approval_detail", record_id=record_id))


@blueprint.route("/assets")
def assets_list():
    asset_kind = request.args.get("kind", "").strip()
    query = request.args.get("q", "").strip()
    records = _assets()
    if asset_kind:
        records = [asset for asset in records if asset.get("asset_kind") == asset_kind]
    if query:
        records = filter_payloads((_asset_search_document(asset) for asset in records), query)
    return render_template(
        "corpdesk/assets_list.html",
        page_title="Assets",
        assets=records,
        active_kind=asset_kind,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/assets/<asset_id>")
def asset_detail(asset_id: str):
    asset = _asset_map().get(asset_id)
    if asset is None:
        return redirect(url_for("corpdesk.assets_list"))
    employee = _employee_map().get(asset.get("assigned_employee_id"))
    replacement_item = _catalog_map().get(asset.get("replacement_catalog_item_id"))
    related_requests = [
        _decorate_request(record) for record in get_state().requests
        if asset_id in record.get("linked_asset_ids", [])
    ]
    maintenance_windows = _maintenance_by_service().get(asset.get("linked_service_id"), [])
    return render_template(
        "corpdesk/asset_detail.html",
        page_title=asset_id,
        asset=asset,
        employee=employee,
        replacement_item=replacement_item,
        action_items=_asset_action_items(asset),
        related_requests=related_requests,
        maintenance_windows=maintenance_windows,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/assets/<asset_id>/replacement")
def asset_replacement_workbench(asset_id: str):
    asset = _asset_map().get(asset_id)
    if asset is None:
        return redirect(url_for("corpdesk.assets_list"))
    replacement_item = _catalog_map().get(asset.get("replacement_catalog_item_id"))
    requester = _employee_map().get(asset.get("assigned_employee_id"))
    if replacement_item is None or requester is None:
        return redirect(url_for("corpdesk.asset_detail", asset_id=asset_id))
    return _render_asset_replacement_workbench(
        asset,
        replacement_item,
        requester,
    )


@blueprint.route("/assets/<asset_id>/replacement", methods=["POST"])
def asset_replacement_submit(asset_id: str):
    asset = _asset_map().get(asset_id)
    if asset is None:
        return redirect(url_for("corpdesk.assets_list"))
    requester = _employee_map().get(asset.get("assigned_employee_id"))
    replacement_item = _catalog_map().get(asset.get("replacement_catalog_item_id"))
    if requester is None or replacement_item is None:
        return redirect(url_for("corpdesk.asset_detail", asset_id=asset_id))

    config, errors, reason_code = _validate_replacement_submission(replacement_item, request.form)
    if errors:
        selected_config = {
            field["name"]: (request.form.get(field["name"]) or "").strip()
            for field in replacement_item.get("config_fields", [])
        }
        return _render_asset_replacement_workbench(
            asset,
            replacement_item,
            requester,
            errors=errors,
            selected_config=selected_config,
            selected_reason_code=(request.form.get("reason_code") or "").strip(),
            status_code=400,
        )

    record = get_state().create_replacement_request(
        asset=asset,
        requester=requester,
        catalog_item=replacement_item,
        config=config,
        reason_code=reason_code,
    )
    return redirect(url_for("corpdesk.request_detail", record_id=record["record_id"], created="1"))


@blueprint.route("/assets/<asset_id>/actions/<item_slug>")
def asset_action_workbench(asset_id: str, item_slug: str):
    asset = _asset_map().get(asset_id)
    if asset is None:
        return redirect(url_for("corpdesk.assets_list"))
    requester = _employee_map().get(asset.get("assigned_employee_id"))
    action_item = _catalog_slug_map().get(item_slug)
    allowed_ids = {item["id"] for item in _asset_action_items(asset)}
    if requester is None or action_item is None or action_item["id"] not in allowed_ids:
        return redirect(url_for("corpdesk.asset_detail", asset_id=asset_id))
    return _render_asset_action_workbench(
        asset,
        action_item,
        requester,
    )


@blueprint.route("/assets/<asset_id>/actions/<item_slug>", methods=["POST"])
def asset_action_submit(asset_id: str, item_slug: str):
    asset = _asset_map().get(asset_id)
    if asset is None:
        return redirect(url_for("corpdesk.assets_list"))
    requester = _employee_map().get(asset.get("assigned_employee_id"))
    action_item = _catalog_slug_map().get(item_slug)
    allowed_ids = {item["id"] for item in _asset_action_items(asset)}
    if requester is None or action_item is None or action_item["id"] not in allowed_ids:
        return redirect(url_for("corpdesk.asset_detail", asset_id=asset_id))

    config, errors, reason_code = _validate_asset_action_submission(action_item, request.form)
    if errors:
        selected_config = {
            field["name"]: (request.form.get(field["name"]) or "").strip()
            for field in action_item.get("config_fields", [])
        }
        return _render_asset_action_workbench(
            asset,
            action_item,
            requester,
            errors=errors,
            selected_config=selected_config,
            selected_reason_code=(request.form.get("reason_code") or "").strip(),
            status_code=400,
        )

    record = get_state().create_request(
        requester=requester,
        catalog_item=action_item,
        config=config,
        linked_asset_ids=[asset["id"]],
        reason_code=reason_code,
        source="asset",
        assign_inventory_pool=False,
    )
    return redirect(url_for("corpdesk.request_detail", record_id=record["record_id"], created="1"))


@blueprint.route("/services")
def services_list():
    criticality = request.args.get("criticality", "").strip()
    query = request.args.get("q", "").strip()
    services = _services()
    if criticality:
        services = [service for service in services if service.get("criticality") == criticality]
    if query:
        services = filter_payloads((_service_search_document(service) for service in services), query)
    return render_template(
        "corpdesk/services_list.html",
        page_title="Services",
        services=services,
        active_criticality=criticality,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/services/<service_id>")
def service_detail(service_id: str):
    service = _service_map().get(service_id)
    if service is None:
        return redirect(url_for("corpdesk.services_list"))
    related_articles = _related_articles_for_service(service_id)
    maintenance_windows = _maintenance_by_service().get(service_id, [])
    related_cis = [asset for asset in _assets() if asset["id"] in service.get("related_ci_ids", [])]
    related_incidents = [
        _decorate_incident(record) for record in get_state().incidents
        if record.get("linked_service_id") == service_id
    ]
    return render_template(
        "corpdesk/service_detail.html",
        page_title=service["name"],
        service=service,
        related_articles=related_articles,
        maintenance_windows=maintenance_windows,
        related_cis=related_cis,
        related_incidents=related_incidents,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/people")
def people_list():
    department = request.args.get("department", "").strip()
    query = request.args.get("q", "").strip()
    people = _employees()
    if department:
        people = [employee for employee in people if employee.get("department") == department]
    if query:
        people = filter_payloads((_employee_search_document(employee) for employee in people), query)
    return render_template(
        "corpdesk/people_list.html",
        page_title="People",
        people=people,
        departments=sorted({employee["department"] for employee in _employees()}),
        active_department=department,
        active_query=query,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/people/<int:employee_id>")
def people_detail(employee_id: int):
    employee = _employee_map().get(employee_id)
    if employee is None:
        return redirect(url_for("corpdesk.people_list"))
    manager = _employee_map().get(employee.get("manager_id"))
    assets = [asset for asset in _assets() if asset.get("assigned_employee_id") == employee_id]
    requests_for_employee = [
        _decorate_request(record) for record in get_state().requests
        if record.get("linked_employee_id") == employee_id
    ]
    incidents_for_employee = [
        _decorate_incident(record) for record in get_state().incidents
        if record.get("linked_employee_id") == employee_id
    ]
    return render_template(
        "corpdesk/people_detail.html",
        page_title=employee["name"],
        employee=employee,
        manager=manager,
        assets=assets,
        requests=requests_for_employee,
        incidents=incidents_for_employee,
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/submit-review")
def submit_review():
    open_assignments = [b for b in _briefs() if b.get("status") == "open"]
    return render_template(
        "corpdesk/submit_review.html",
        page_title="Submit for Review",
        summary=_processed_summary(),
        open_assignments_count=len(open_assignments),
        open_assignment_ids=[b["brief_id"] for b in open_assignments],
        virtual_now_display=get_state().virtual_now_display(),
    )


@blueprint.route("/submit-review", methods=["POST"])
def submit_review_post():
    get_state().submit_for_review(
        {
            "submission_status": request.form.get("submission_status", "complete"),
        }
    )
    return redirect(url_for("corpdesk.home"))
