"""Integration tests for the wave6 after-sales website extensions.

Covers:
- exchange endpoint (request_type ∈ {exchange, replacement})
- new reasons (wrong_size, defective, quality_issue, received_late)
- multi-request unlock (refund + refund on different items, refund + exchange concurrently)
- confirm-receipt status transition (approved → completed)
- accept-offer / decline-offer (partial_offer → approved | rejected)
"""
from __future__ import annotations

import pytest

from cwb.server.shopping.state import get_state


def _seed_delivered_order(client, order_id: int, items: list[dict], **extra) -> None:
    payload = {
        "seed_orders": [
            {
                "order_id": order_id,
                "fulfillment_status": "delivered",
                "items": items,
                **extra,
            }
        ]
    }
    response = client.post("/api/shopping/seed_state", json=payload)
    assert response.status_code == 200


def test_exchange_endpoint_renders_form(client):
    _seed_delivered_order(client, 51001, [{"product_id": 1, "quantity": 1}])
    response = client.get("/shopping/orders/51001/after-sales/exchange")
    assert response.status_code == 200
    body = response.data.decode()
    assert "Request exchange or replacement" in body
    # Reason options for exchange flow include wrong_size + defective
    assert "Wrong size or fit" in body
    assert "Defective item" in body
    # Type options: exchange + replacement
    assert "value=\"exchange\"" in body
    assert "value=\"replacement\"" in body


def test_exchange_post_records_exchange_request(client):
    _seed_delivered_order(client, 51002, [{"product_id": 1, "quantity": 1}])
    response = client.post(
        "/shopping/orders/51002/after-sales/exchange",
        data={
            "request_type": "exchange",
            "product_ids": "1",
            "reason_code": "wrong_size",
            "reason_note": "size too small",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    requests = get_state().get_order(51002).get("after_sales_requests", [])
    assert len(requests) == 1
    assert requests[0]["type"] == "exchange"
    assert requests[0]["reason_code"] == "wrong_size"
    assert requests[0]["status"] == "submitted"


def test_exchange_post_replacement_with_defective_reason(client):
    _seed_delivered_order(client, 51003, [{"product_id": 1, "quantity": 1}])
    response = client.post(
        "/shopping/orders/51003/after-sales/exchange",
        data={
            "request_type": "replacement",
            "product_ids": "1",
            "reason_code": "defective",
            "reason_note": "",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    requests = get_state().get_order(51003).get("after_sales_requests", [])
    assert requests[0]["type"] == "replacement"
    assert requests[0]["reason_code"] == "defective"


def test_refund_endpoint_supports_new_reasons(client):
    _seed_delivered_order(client, 51004, [{"product_id": 1, "quantity": 1}])
    # quality_issue is now offered (was missing before A.2)
    response = client.post(
        "/shopping/orders/51004/after-sales/refund",
        data={
            "request_type": "return_refund",
            "product_ids": "1",
            "reason_code": "quality_issue",
            "reason_note": "rattling",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    requests = get_state().get_order(51004).get("after_sales_requests", [])
    assert requests[0]["reason_code"] == "quality_issue"


def test_refund_supports_received_late_reason(client):
    _seed_delivered_order(client, 51005, [{"product_id": 1, "quantity": 1}])
    response = client.post(
        "/shopping/orders/51005/after-sales/refund",
        data={
            "request_type": "refund",
            "product_ids": "1",
            "reason_code": "received_late",
            "reason_note": "9 days late",
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    requests = get_state().get_order(51005).get("after_sales_requests", [])
    assert requests[0]["reason_code"] == "received_late"
    assert requests[0]["type"] == "refund"


def test_multi_request_on_different_items_succeeds(client):
    _seed_delivered_order(
        client, 51006,
        [{"product_id": 1, "quantity": 1}, {"product_id": 2, "quantity": 1}],
    )
    # First refund covers item 1
    r1 = client.post(
        "/shopping/orders/51006/after-sales/refund",
        data={
            "request_type": "return_refund", "product_ids": "1",
            "reason_code": "damaged", "reason_note": "",
        },
        follow_redirects=False,
    )
    assert r1.status_code == 302
    # Second refund covers item 2 — should be allowed (multi-request unlock)
    r2 = client.post(
        "/shopping/orders/51006/after-sales/refund",
        data={
            "request_type": "partial_refund", "product_ids": "2",
            "reason_code": "missing_parts", "reason_note": "",
        },
        follow_redirects=False,
    )
    assert r2.status_code == 302
    requests = get_state().get_order(51006).get("after_sales_requests", [])
    assert len(requests) == 2
    pids_per_request = [tuple(rec["item_product_ids"]) for rec in requests]
    assert (1,) in pids_per_request
    assert (2,) in pids_per_request


def test_refund_blocks_double_request_on_same_item(client):
    _seed_delivered_order(client, 51007, [{"product_id": 1, "quantity": 1}])
    r1 = client.post(
        "/shopping/orders/51007/after-sales/refund",
        data={
            "request_type": "return_refund", "product_ids": "1",
            "reason_code": "damaged", "reason_note": "",
        },
        follow_redirects=False,
    )
    assert r1.status_code == 302
    # Second refund on same item — UI hides it from eligible_items so the form
    # validates "select at least one item" and re-renders with error.
    r2 = client.post(
        "/shopping/orders/51007/after-sales/refund",
        data={
            "request_type": "refund", "product_ids": "1",
            "reason_code": "missing_parts", "reason_note": "",
        },
        follow_redirects=False,
    )
    assert r2.status_code == 200  # re-renders form with error
    requests = get_state().get_order(51007).get("after_sales_requests", [])
    assert len(requests) == 1


def test_refund_and_exchange_can_coexist_on_different_items(client):
    _seed_delivered_order(
        client, 51008,
        [{"product_id": 1, "quantity": 1}, {"product_id": 2, "quantity": 1}],
    )
    r1 = client.post(
        "/shopping/orders/51008/after-sales/refund",
        data={
            "request_type": "return_refund", "product_ids": "1",
            "reason_code": "damaged", "reason_note": "",
        },
        follow_redirects=False,
    )
    assert r1.status_code == 302
    r2 = client.post(
        "/shopping/orders/51008/after-sales/exchange",
        data={
            "request_type": "exchange", "product_ids": "2",
            "reason_code": "wrong_size", "reason_note": "",
        },
        follow_redirects=False,
    )
    assert r2.status_code == 302
    requests = get_state().get_order(51008).get("after_sales_requests", [])
    types = sorted([rec["type"] for rec in requests])
    assert types == ["exchange", "return_refund"]


def test_confirm_receipt_transitions_approved_to_completed(client):
    _seed_delivered_order(
        client, 51009,
        [{"product_id": 1, "quantity": 1}],
        after_sales_requests=[{
            "type": "return_refund",
            "reason_code": "damaged",
            "status": "approved",
            "item_product_ids": [1],
        }],
    )
    state = get_state()
    rid = state.get_order(51009)["after_sales_requests"][0]["request_id"]
    response = client.post(
        f"/shopping/orders/51009/after-sales/{rid}/confirm-receipt",
        follow_redirects=False,
    )
    assert response.status_code == 302
    rec = state.get_order(51009)["after_sales_requests"][0]
    assert rec["status"] == "completed"


def test_confirm_receipt_rejects_non_approved_status(client):
    _seed_delivered_order(
        client, 51010,
        [{"product_id": 1, "quantity": 1}],
        after_sales_requests=[{
            "type": "return_refund",
            "reason_code": "damaged",
            "status": "submitted",
            "item_product_ids": [1],
        }],
    )
    state = get_state()
    rid = state.get_order(51010)["after_sales_requests"][0]["request_id"]
    response = client.post(
        f"/shopping/orders/51010/after-sales/{rid}/confirm-receipt",
        follow_redirects=False,
    )
    # Refuses to transition (flashes warning, redirects without status change)
    assert response.status_code == 302
    rec = state.get_order(51010)["after_sales_requests"][0]
    assert rec["status"] == "submitted"  # unchanged


def test_accept_offer_transitions_partial_offer_to_approved(client):
    _seed_delivered_order(
        client, 51011,
        [{"product_id": 1, "quantity": 1}],
        after_sales_requests=[{
            "type": "return_refund",
            "reason_code": "damaged",
            "status": "partial_offer",
            "item_product_ids": [1],
        }],
    )
    state = get_state()
    rid = state.get_order(51011)["after_sales_requests"][0]["request_id"]
    response = client.post(
        f"/shopping/orders/51011/after-sales/{rid}/accept-offer",
        follow_redirects=False,
    )
    assert response.status_code == 302
    rec = state.get_order(51011)["after_sales_requests"][0]
    assert rec["status"] == "approved"


def test_decline_offer_transitions_partial_offer_to_rejected(client):
    _seed_delivered_order(
        client, 51012,
        [{"product_id": 1, "quantity": 1}],
        after_sales_requests=[{
            "type": "return_refund",
            "reason_code": "damaged",
            "status": "partial_offer",
            "item_product_ids": [1],
        }],
    )
    state = get_state()
    rid = state.get_order(51012)["after_sales_requests"][0]["request_id"]
    response = client.post(
        f"/shopping/orders/51012/after-sales/{rid}/decline-offer",
        follow_redirects=False,
    )
    assert response.status_code == 302
    rec = state.get_order(51012)["after_sales_requests"][0]
    assert rec["status"] == "rejected"


def test_after_sales_options_page_shows_exchange_link(client):
    _seed_delivered_order(client, 51013, [{"product_id": 1, "quantity": 1}])
    response = client.get("/shopping/orders/51013/after-sales")
    assert response.status_code == 200
    body = response.data.decode()
    assert "Request exchange or replacement" in body


def test_existing_request_list_shows_status_action_buttons(client):
    _seed_delivered_order(
        client, 51014,
        [{"product_id": 1, "quantity": 1}],
        after_sales_requests=[{
            "type": "return_refund",
            "reason_code": "damaged",
            "status": "approved",
            "item_product_ids": [1],
        }],
    )
    response = client.get("/shopping/orders/51014/after-sales")
    body = response.data.decode()
    assert "Confirm receipt" in body


def test_partial_offer_status_renders_accept_decline_buttons(client):
    _seed_delivered_order(
        client, 51015,
        [{"product_id": 1, "quantity": 1}],
        after_sales_requests=[{
            "type": "return_refund",
            "reason_code": "damaged",
            "status": "partial_offer",
            "item_product_ids": [1],
            "resolution_summary": "Store offers $25 partial refund.",
        }],
    )
    response = client.get("/shopping/orders/51015/after-sales")
    body = response.data.decode()
    assert "Accept partial offer" in body
    assert "Decline offer" in body
