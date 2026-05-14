"""Regression tests for the redesigned shopping shop pages."""

import pytest

from cwb.server.app import create_app
from cwb.server.shopping.data_loader import load_coupons, load_products, load_shops
from cwb.server.shopping.routes import (
    _build_product_index,
    _product_seed_price,
    _resolve_section_from_list,
    _sort_shop_products,
    _visible_shop_sections,
)


pytestmark = pytest.mark.skipif(
    len(load_products(create_app().config["DATA_DIR"] / "shopping")) <= 3,
    reason="shop-page regression assertions require the fuller shopping catalog",
)


def test_shop_homepage_uses_storefront_browser_layout_without_trust_snapshot(client):
    response = client.get("/shopping/shop/3")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Store offers" in html
    assert 'aria-label="Store sections"' in html
    assert "Sort by" in html
    assert "Follow shop" in html
    assert "Join membership" in html
    assert "View shop profile" in html
    assert "VoltWell Direct" in html
    assert "Claim offers here, then select them explicitly during checkout." not in html
    assert "Trust snapshot" not in html
    assert "About this store" not in html
    assert "Featured products" not in html
    assert "Top sellers" not in html
    assert "Shipping Policy" not in html


def test_shop_profile_page_renders_detailed_metrics_without_hidden_tags(client):
    response = client.get("/shopping/shop/2/profile")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Detailed scorecard" in html
    assert "Product quality" in html
    assert "Logistics speed" in html
    assert "Service support" in html
    assert "Certifications and highlights" in html
    assert "Policies and support" in html
    assert "_profile_tags" not in html
    assert "manipulated_positive_reviews" not in html


def test_follow_and_member_coupon_gating_are_stateful(client):
    client.post("/api/reset?full=true")
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        coupons = load_coupons(data_dir)
    follow_coupon = next(c for c in coupons if c.get("claim_method") == "follow")
    member_coupon = next(c for c in coupons if c.get("claim_method") == "member")

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": follow_coupon["id"], "referer": f"/shopping/shop/{follow_coupon['shop_id']}"},
        follow_redirects=True,
    )
    state = client.get("/api/shopping/state").get_json()
    assert follow_coupon["id"] not in state["claimed_coupons"]

    follow_response = client.post(
        f"/shopping/shop/{follow_coupon['shop_id']}/follow",
        data={"referer": f"/shopping/shop/{follow_coupon['shop_id']}"},
        follow_redirects=True,
    )
    assert follow_response.status_code == 200
    assert "Following" in follow_response.get_data(as_text=True)

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": follow_coupon["id"], "referer": f"/shopping/shop/{follow_coupon['shop_id']}"},
        follow_redirects=True,
    )
    state = client.get("/api/shopping/state").get_json()
    assert follow_coupon["shop_id"] in state["followed_shops"]
    assert follow_coupon["id"] in state["claimed_coupons"]
    assert member_coupon["id"] not in state["claimed_coupons"]

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": member_coupon["id"], "referer": f"/shopping/shop/{member_coupon['shop_id']}"},
        follow_redirects=True,
    )
    state = client.get("/api/shopping/state").get_json()
    assert member_coupon["id"] not in state["claimed_coupons"]

    member_response = client.post(
        f"/shopping/shop/{member_coupon['shop_id']}/membership",
        data={"referer": f"/shopping/shop/{member_coupon['shop_id']}"},
        follow_redirects=True,
    )
    assert member_response.status_code == 200
    assert "Membership active" in member_response.get_data(as_text=True)

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": member_coupon["id"], "referer": f"/shopping/shop/{member_coupon['shop_id']}"},
        follow_redirects=True,
    )
    state = client.get("/api/shopping/state").get_json()
    assert member_coupon["shop_id"] in state["member_shops"]
    assert member_coupon["id"] in state["claimed_coupons"]


def test_direct_shop_coupon_remains_claimable_without_follow_or_membership(client):
    client.post("/api/reset?full=true")
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        direct_coupon = next(
            c for c in load_coupons(data_dir)
            if c.get("source") == "shop" and c.get("claim_method") == "direct"
        )

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": direct_coupon["id"], "referer": f"/shopping/shop/{direct_coupon['shop_id']}"},
        follow_redirects=True,
    )

    state = client.get("/api/shopping/state").get_json()
    assert direct_coupon["id"] in state["claimed_coupons"]


def test_shop_section_sorting_is_deterministic_and_product_page_links_to_profile(client):
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        shops = load_shops(data_dir)
        products = _build_product_index(load_products(data_dir), shops)
        product_map = {product["id"]: product for product in products}
        shop = next(record for record in shops if record["id"] == 3)
        visible_sections = _visible_shop_sections(shop)
        active_section, section_products = _resolve_section_from_list(visible_sections, product_map, "all")
        sorted_by_sales = _sort_shop_products(section_products, "sales")
        sorted_by_price_asc = _sort_shop_products(section_products, "price_asc")
        sorted_by_price_desc = _sort_shop_products(section_products, "price_desc")

    assert all(section["slug"] != "best-sellers" for section in visible_sections)
    assert active_section["slug"] == "all"
    assert [product["id"] for product in section_products] == active_section["product_ids"]
    assert [product["monthly_sold_count"] for product in sorted_by_sales] == sorted(
        [product["monthly_sold_count"] for product in section_products],
        reverse=True,
    )
    assert [_product_seed_price(product) for product in sorted_by_price_asc] == sorted(
        [_product_seed_price(product) for product in section_products]
    )
    assert [_product_seed_price(product) for product in sorted_by_price_desc] == sorted(
        [_product_seed_price(product) for product in section_products],
        reverse=True,
    )

    response = client.get("/shopping/product/1")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "/shopping/shop/1/profile" in html
    assert "/shopping/shop/1" in html


def test_all_catalog_shop_pages_render(client):
    app = create_app()
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        shops = load_shops(data_dir)

    for shop in shops:
        storefront = client.get(f"/shopping/shop/{shop['id']}")
        assert storefront.status_code == 200, shop["id"]
        assert shop["name"] in storefront.get_data(as_text=True)

        profile = client.get(f"/shopping/shop/{shop['id']}/profile")
        assert profile.status_code == 200, shop["id"]
        assert shop["name"] in profile.get_data(as_text=True)
