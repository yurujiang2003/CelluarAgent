"""Portal regressions for the CorpDesk environment."""

from __future__ import annotations

import pytest

from cwb.server.corpdesk.routes import _search_records


def test_root_index_lists_both_sites(client):
    response = client.get("/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Shopping" in html
    assert "CorpDesk" in html


def test_corpdesk_home_uses_only_local_assets(client):
    response = client.get("/corpdesk/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "cdn." not in html
    assert "/shopping/static/shopping.css" in html
    assert "/corpdesk/static/corpdesk.css" in html


def test_corpdesk_stylesheet_is_served_locally(client):
    response = client.get("/corpdesk/static/corpdesk.css")

    assert response.status_code == 200
    css = response.get_data(as_text=True)

    assert ".corpdesk-navbar" in css
    assert ".corpdesk-table" in css


@pytest.mark.parametrize(
    "path",
    [
        "/corpdesk/",
        "/corpdesk/my-work",
        "/corpdesk/reports",
        "/corpdesk/search?q=payroll",
        "/corpdesk/knowledge",
        "/corpdesk/catalog",
        "/corpdesk/requests",
        "/corpdesk/incidents",
        "/corpdesk/approvals",
        "/corpdesk/assets",
        "/corpdesk/services",
        "/corpdesk/people",
        "/corpdesk/submit-review",
    ],
)
def test_corpdesk_core_pages_render(path: str, client):
    response = client.get(path)

    assert response.status_code == 200


def test_corpdesk_internal_state_api_is_not_browser_accessible(browser_client):
    response = browser_client.get("/api/corpdesk/state")

    assert response.status_code == 403


def test_corpdesk_seed_state_api_requires_internal_header(browser_client):
    response = browser_client.post("/api/corpdesk/seed_state", json={"virtual_now": "2026-04-28T10:00:00"})

    assert response.status_code == 403


def test_global_search_indexes_visible_content_across_objects(client):
    with client.application.test_request_context("/corpdesk/search?q=Exec%20Mobility%2014"):
        results = _search_records("Exec Mobility 14")

    assert any(employee["name"] == "Yuki Tanaka" for employee in results["people"])
    assert any(article["slug"] == "endpoint-standard-bundle-reference" for article in results["articles"])

    with client.application.test_request_context("/corpdesk/search?q=AST-LAP-3001"):
        asset_results = _search_records("AST-LAP-3001")

    assert any(asset["id"] == "AST-LAP-3001" for asset in asset_results["assets"])

    with client.application.test_request_context("/corpdesk/search?q=Monthly%20payroll%20close%20window"):
        service_results = _search_records("Monthly payroll close window")

    assert any(service["id"] == "SVC-PAYROLL" for service in service_results["services"])


def test_global_search_does_not_index_report_row_ids(client):
    with client.application.test_request_context("/corpdesk/search?q=POOL-LAP-LEN15-LON"):
        results = _search_records("POOL-LAP-LEN15-LON")

    assert results["pages"] == []


def test_global_search_does_not_index_machine_tokens(client):
    with client.application.test_request_context("/corpdesk/search?q=cost_threshold_exceeded"):
        results = _search_records("cost_threshold_exceeded")

    assert results["approvals"] == []
    assert results["requests"] == []
    assert results["incidents"] == []


def test_global_search_supports_basic_result_type_filter(client):
    with client.application.test_request_context("/corpdesk/search?q=Exec%20Mobility%2014&type=people"):
        results = _search_records("Exec Mobility 14", "people")

    assert any(employee["name"] == "Yuki Tanaka" for employee in results["people"])
    assert results["articles"] == []
    assert results["catalog_items"] == []

    response = client.get("/corpdesk/search?q=Exec+Mobility+14&type=people")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "search-filter-chip is-active" in html
    assert "Yuki Tanaka" in html
    assert "Endpoint standard bundle reference" not in html


def test_people_and_approvals_lists_support_query_filtering(client):
    client.post("/api/reset?envs=corpdesk")

    people_response = client.get("/corpdesk/people?q=Exec+Mobility+14")
    people_html = people_response.get_data(as_text=True)

    assert people_response.status_code == 200
    assert "Yuki Tanaka" in people_html

    approvals_response = client.get("/corpdesk/approvals?q=Linh+Pham")
    approvals_html = approvals_response.get_data(as_text=True)

    assert approvals_response.status_code == 200
    assert "APR-6001" in approvals_html


def test_approval_workbench_uses_business_labels_not_machine_tokens(client):
    client.post("/api/reset?envs=corpdesk")

    response = client.get("/corpdesk/approvals/APR-6001/workbench")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Role or plan mismatch" in html
    assert "invalid_role_or_plan" not in html
