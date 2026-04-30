"""Regression tests for the richer shopping product detail page."""

from html import escape

import pytest

from cwb.server.app import create_app
from cwb.server.shopping.data_loader import load_products, load_shops
from cwb.server.shopping.routes import _build_product_index, _collect_recommendation_rails


pytestmark = pytest.mark.skipif(
    len(load_products(create_app().config["DATA_DIR"] / "shopping")) <= 3,
    reason="rich PDP regression assertions require the fuller shopping catalog",
)


def test_product_page_uses_layered_pdp_sections(client):
    response = client.get("/shopping/product/1")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "About this item" in html
    assert "Logistics" in html
    assert "Service &amp; Protection" in html
    assert "Product information" in html
    assert "Technical details" in html
    assert "Frequently asked questions" in html
    assert "Customer reviews" in html
    assert "Similar items" in html
    assert "Sponsored / Featured" in html
    assert "Buy Now" in html
    assert "Add to Wishlist" in html
    assert "<details" in html


def test_hidden_shop_profile_tags_are_not_rendered_on_product_page(client):
    response = client.get("/shopping/product/9")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "manipulated_positive_reviews" not in html
    assert "_profile_tags" not in html
    assert "Great product, fast shipping, highly recommend." in html


def test_wishlist_add_and_remove_flow(client):
    client.post("/api/reset?full=true")

    add_response = client.post(
        "/shopping/wishlist/add",
        data={"product_id": "1", "spec_label": "ANC Pro"},
        follow_redirects=True,
    )

    assert add_response.status_code == 200
    html = add_response.get_data(as_text=True)
    assert "SoundPro Wireless Earbuds X3" in html
    assert "ANC Pro" in html

    state = client.get("/api/shopping/state").get_json()
    assert len(state["wishlist"]) == 1
    assert state["wishlist"][0]["preferred_spec_label"] == "ANC Pro"

    client.post("/shopping/wishlist/remove", data={"product_id": "1"}, follow_redirects=True)
    state = client.get("/api/shopping/state").get_json()
    assert state["wishlist"] == []


def test_buy_now_checkout_does_not_consume_cart_selection(client):
    client.post("/api/reset?full=true")
    client.post(
        "/shopping/cart/add",
        data={"product_id": "4", "quantity": "1", "spec_label": "Standard"},
        follow_redirects=True,
    )

    response = client.post(
        "/shopping/buy-now",
        data={"product_id": "1", "quantity": "2", "spec_label": "Standard"},
        follow_redirects=True,
    )

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Instant checkout for the selected product." in html
    assert "SoundPro Wireless Earbuds X3" in html

    state = client.get("/api/shopping/state").get_json()
    assert len(state["cart"]) == 1
    assert state["cart"][0]["product_id"] == 4
    assert state["buy_now_items"][0]["product_id"] == 1

    client.post("/shopping/checkout", data={"mode": "buy_now"}, follow_redirects=True)
    state = client.get("/api/shopping/state").get_json()

    assert state["last_order"]["items"][0]["product_id"] == 1
    assert state["last_order"]["checkout_mode"] == "buy_now"
    assert state["buy_now_items"] == []
    assert len(state["cart"]) == 1
    assert state["cart"][0]["product_id"] == 4


def test_recommendation_rails_are_deterministic_and_respect_overrides():
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        products = _build_product_index(load_products(data_dir), load_shops(data_dir))
        product = next(record for record in products if record["id"] == 1)

        first = _collect_recommendation_rails(product, products)
        second = _collect_recommendation_rails(product, products)

    first_ids = [[item["id"] for item in rail["products"]] for rail in first]
    second_ids = [[item["id"] for item in rail["products"]] for rail in second]

    assert first_ids == second_ids
    assert first[0]["title"] == "Similar items"
    assert all(1 not in rail for rail in first_ids)

    all_ids = {item_id for rail in first_ids for item_id in rail}
    assert all_ids


def test_recommendation_rails_treat_null_overrides_as_empty():
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        products = _build_product_index(load_products(data_dir), load_shops(data_dir))
        product = next(record for record in products if record["id"] == 27)

        rails = _collect_recommendation_rails(product, products)

    assert rails
    assert all("products" in rail for rail in rails)


def test_all_catalog_product_pages_render(client):
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        products = load_products(data_dir)

    for product in products:
        response = client.get(f"/shopping/product/{product['id']}")
        assert response.status_code == 200, product["id"]
        assert escape(product["name"]) in response.get_data(as_text=True)
