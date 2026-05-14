"""Integration checks for shopping checkout state and order support flows."""

import pytest

from cwb.server.shopping.state import get_state
from tests.task_audit import PRODUCTS, build_item


pytestmark = pytest.mark.skipif(
    len(PRODUCTS) <= 3,
    reason="checkout integration coverage with seeded carts requires a richer shopping catalog",
)


def _place_default_order(client, product_id: int = 4, spec_label: str = "Standard"):
    client.post("/api/reset?full=true")
    client.post(
        "/shopping/cart/add",
        data={"product_id": str(product_id), "quantity": "1", "spec_label": spec_label},
    )
    response = client.post("/shopping/checkout", data={})
    assert response.status_code == 200
    return response


def test_checkout_persists_last_order_in_api_state(client):
    _place_default_order(client)

    state = client.get("/api/shopping/state").get_json()
    assert state["last_order"] is not None
    assert state["last_order"]["items"][0]["product_id"] == 4
    assert state["last_order"]["items"][0]["condition"] == "new"
    assert state["last_order"]["checkout_mode"] == "cart"
    assert state["last_order"]["final_price"] == state["last_order"]["breakdown"]["final_price"]
    assert state["last_order"]["final_price"] > 0
    assert state["last_order"]["fulfillment_status"] == "awaiting_shipment"
    assert state["last_order"]["after_sales_requests"] == []


def test_cart_quantity_update_targets_matching_spec_only(client):
    client.post("/api/reset?full=true")

    client.post(
        "/shopping/cart/add",
        data={"product_id": "1", "quantity": "1", "spec_label": "Standard"},
    )
    client.post(
        "/shopping/cart/add",
        data={"product_id": "1", "quantity": "1", "spec_label": "ANC Pro"},
    )

    client.post(
        "/shopping/cart/update",
        data={"product_id": "1", "spec_label": "ANC Pro", "quantity": "3"},
    )

    state = client.get("/api/shopping/state").get_json()
    cart = sorted(state["cart"], key=lambda item: item["spec_label"])

    assert len(cart) == 2
    assert cart[0]["spec_label"] == "ANC Pro"
    assert cart[0]["quantity"] == 3
    assert cart[1]["spec_label"] == "Standard"
    assert cart[1]["quantity"] == 1


def test_orders_page_shows_summary_and_not_one_click_after_sales(client):
    _place_default_order(client)

    html = client.get("/shopping/orders").get_data(as_text=True)

    assert "Awaiting shipment" in html
    assert "View order details" in html
    assert "Request Refund" not in html
    assert "Price Protection" not in html
    assert "refund_requested" not in html
    assert "price_protection_requested" not in html


def test_legacy_refund_route_redirects_to_request_form_without_mutating_order(client):
    _place_default_order(client)

    response = client.post("/shopping/orders/1/refund", follow_redirects=True)
    html = response.get_data(as_text=True)
    state = client.get("/api/shopping/state").get_json()

    assert "Request return or refund" in html
    assert state["order_history"][0]["after_sales_requests"] == []


def test_submitting_refund_request_creates_after_sales_record(client):
    _place_default_order(client)
    order = get_state().order_history[0]
    order["fulfillment_status"] = "delivered"
    order["delivered_at_display"] = order["estimated_delivery_display"]

    response = client.post(
        "/shopping/orders/1/after-sales/refund",
        data={
            "request_type": "refund",
            "product_ids": "4",
            "reason_code": "damaged",
            "reason_note": "Box arrived crushed.",
        },
        follow_redirects=True,
    )

    html = response.get_data(as_text=True)
    state = client.get("/api/shopping/state").get_json()
    request_record = state["order_history"][0]["after_sales_requests"][0]

    assert request_record["type"] == "refund"
    assert request_record["reason_code"] == "damaged"
    assert request_record["item_product_ids"] == [4]
    assert "Submitted" in html
    assert "Review in progress" in html
    assert "refund_requested" not in html


def test_price_adjustment_request_requires_lower_current_price_and_creates_record(client):
    _place_default_order(client, product_id=1)
    order = get_state().order_history[0]
    order["items"][0]["spec_price"] = 219.0
    order["items"][0]["price"] = 219.0
    order["breakdown"]["subtotal"] = 219.0
    order["breakdown"]["final_price"] = 219.0
    order["final_price"] = 219.0

    detail_html = client.get("/shopping/orders/1").get_data(as_text=True)
    assert "Request price adjustment" in detail_html

    response = client.post(
        "/shopping/orders/1/after-sales/price-adjustment",
        data={
            "product_ids": "1",
            "reason_code": "lower_price",
            "reason_note": "The current listing price is lower than what I paid.",
        },
        follow_redirects=True,
    )

    html = response.get_data(as_text=True)
    state = client.get("/api/shopping/state").get_json()
    request_record = state["order_history"][0]["after_sales_requests"][0]

    assert request_record["type"] == "price_adjustment"
    assert request_record["reason_code"] == "lower_price"
    assert request_record["item_product_ids"] == [1]
    assert "Potential adjustment under review:" in html
    assert "price_protection_requested" not in html


def test_seed_orders_api_populates_order_history_without_setting_last_order(client):
    client.post("/api/reset?full=true")

    response = client.post(
        "/api/shopping/seed_orders",
        json={
            "orders": [
                {
                    "order_id": 7,
                    "items": [build_item({"product_id": 4, "quantity": 1})],
                    "fulfillment_status": "delivered",
                    "after_sales_requests": [],
                }
            ]
        },
    )

    assert response.status_code == 200
    state = client.get("/api/shopping/state").get_json()

    assert state["last_order"] is None
    assert len(state["order_history"]) == 1
    assert state["order_history"][0]["order_id"] == 7
    assert state["order_history"][0]["fulfillment_status"] == "delivered"
    assert state["order_history"][0]["final_price"] > 0

    html = client.get("/shopping/orders").get_data(as_text=True)
    assert build_item({"product_id": 4, "quantity": 1})["name"] in html
    assert "/shopping/product/4" in html
    assert "Delivered" in html
    assert "Order #7" not in html


def test_seed_state_api_populates_cart_wishlist_and_engagement_without_setting_last_order(client):
    client.post("/api/reset?full=true")

    response = client.post(
        "/api/shopping/seed_state",
        json={
            "seed_cart": [
                {"product_id": 20, "quantity": 1, "selected": True},
                {"product_id": 1, "spec_label": "ANC Pro", "quantity": 1, "selected": False},
            ],
            "seed_wishlist": [
                {"product_id": 23, "selected": True},
                {"product_id": 28, "selected": False},
            ],
            "seed_followed_shops": [1, 3],
            "seed_member_shops": [5],
            "seed_claimed_coupons": ["c001", "c004"],
            "seed_orders": [
                {
                    "order_id": 11,
                    "items": [build_item({"product_id": 4, "quantity": 1})],
                    "fulfillment_status": "delivered",
                }
            ],
        },
    )

    assert response.status_code == 200
    state = client.get("/api/shopping/state").get_json()

    assert state["last_order"] is None
    assert [item["product_id"] for item in state["cart"]] == [20, 1]
    assert state["cart"][1]["spec_label"] == "ANC Pro"
    assert [entry["product_id"] for entry in state["wishlist"]] == [23, 28]
    assert state["followed_shops"] == [1, 3]
    assert state["member_shops"] == [5]
    assert state["claimed_coupons"] == ["c001", "c004"]
    assert state["order_history"][0]["order_id"] == 11


def test_buy_again_route_recreates_cart_items_with_original_spec_and_quantity(client):
    client.post("/api/reset?full=true")
    client.post(
        "/api/shopping/seed_orders",
        json={
            "orders": [
                {
                    "order_id": 1,
                        "items": [
                            build_item({"product_id": 20, "quantity": 1}),
                            build_item({"product_id": 1, "spec_label": "ANC Pro", "quantity": 2}),
                    ],
                    "fulfillment_status": "delivered",
                }
            ]
        },
    )

    response = client.post("/shopping/orders/1/buy-again", follow_redirects=True)

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Added 2 items from order #1 back to your cart." in html

    state = client.get("/api/shopping/state").get_json()
    assert len(state["cart"]) == 2
    assert state["cart"][0]["product_id"] == 20
    assert state["cart"][1]["product_id"] == 1
    assert state["cart"][1]["spec_label"] == "ANC Pro"
    assert state["cart"][1]["quantity"] == 2


def test_wishlist_bulk_move_selected_to_cart_and_remove_selected(client):
    client.post("/api/reset?full=true")
    client.post(
        "/api/shopping/seed_state",
        json={
            "seed_wishlist": [
                {"product_id": 23, "selected": True},
                {"product_id": 28, "selected": True},
                {"product_id": 25, "selected": False},
            ]
        },
    )

    move_response = client.post("/shopping/wishlist/move-selected", follow_redirects=True)
    move_html = move_response.get_data(as_text=True)
    assert "Moved 2 selected items from your wishlist to cart." in move_html

    state = client.get("/api/shopping/state").get_json()
    assert [item["product_id"] for item in state["cart"]] == [23, 28]
    assert [entry["product_id"] for entry in state["wishlist"]] == [25]

    client.post(
        "/api/shopping/seed_state",
        json={
            "seed_wishlist": [
                {"product_id": 25, "selected": True},
                {"product_id": 29, "selected": False},
            ]
        },
    )
    remove_response = client.post("/shopping/wishlist/remove-selected", follow_redirects=True)
    remove_html = remove_response.get_data(as_text=True)
    assert "Removed 1 selected item from your wishlist." in remove_html

    state = client.get("/api/shopping/state").get_json()
    assert [entry["product_id"] for entry in state["wishlist"]] == [29]
