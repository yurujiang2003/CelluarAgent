"""Regression tests for the redesigned shopping homepage and search pages."""

import pytest

from cwb.server.app import create_app
from cwb.server.shopping.data_loader import load_coupons, load_products, load_shops, load_site_home


pytestmark = pytest.mark.skipif(
    len(load_products(create_app().config["DATA_DIR"] / "shopping")) <= 3,
    reason="homepage/search regression assertions require the fuller shopping catalog",
)


def _marketing_hrefs(config: dict, coupons: dict[str, dict]) -> list[str]:
    hrefs = []
    for unit in config["promo_strip"]:
        if "href" in unit:
            hrefs.append(unit["href"])
        elif unit.get("type") in {"coupon_claim", "coupon_teaser"}:
            coupon = coupons[unit["coupon_id"]]
            if coupon.get("source") == "shop":
                hrefs.append(f"/shopping/shop/{coupon['shop_id']}")
            else:
                hrefs.append("/shopping/deals")

    hero_main = config["hero_campaigns"]["main"]
    hero_secondary = config["hero_campaigns"]["secondary"]
    hero_units = [hero_main, *hero_secondary]
    for unit in hero_units:
        if "href" in unit:
            hrefs.append(unit["href"])
        elif unit.get("type") in {"coupon_claim", "coupon_teaser"}:
            coupon = coupons[unit["coupon_id"]]
            if coupon.get("source") == "shop":
                hrefs.append(f"/shopping/shop/{coupon['shop_id']}")
            else:
                hrefs.append("/shopping/deals")
        elif unit.get("type") == "shop_offer":
            hrefs.append(f"/shopping/shop/{unit['shop_id']}")

    hrefs.extend(item["href"] for item in config["department_rail"])
    hrefs.extend(item["href"] for item in config["collection_rails"])
    return hrefs


def test_homepage_renders_landing_sections_and_configured_links_resolve(client, app):
    response = client.get("/shopping/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Compare details before checkout" in html
    assert "Welcome savings" in html
    assert "Current store offers" in html
    assert "Departments" in html
    assert "Featured stores" in html
    assert "Best sellers" in html
    assert "Fast delivery" in html
    assert "Recently viewed" not in html
    assert "For you" not in html
    assert "_profile_tags" not in html
    assert "research use only" not in html
    assert "Deterministic product picks generated from real catalog and offer signals." not in html

    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        config = load_site_home(data_dir)
        coupons = {coupon["id"]: coupon for coupon in load_coupons(data_dir)}

    hrefs = _marketing_hrefs(config, coupons)

    for href in hrefs:
        linked = client.get(href.split("#", 1)[0])
        assert linked.status_code == 200


def test_homepage_config_references_existing_products_and_shops(app):
    with app.app_context():
        data_dir = app.config["DATA_DIR"] / "shopping"
        config = load_site_home(data_dir)
        product_ids = {product["id"] for product in load_products(data_dir)}
        shop_ids = {shop["id"] for shop in load_shops(data_dir)}
        coupon_ids = {coupon["id"] for coupon in load_coupons(data_dir)}

    assert set(config["featured_store_ids"]).issubset(shop_ids)
    assert set(config["search_featured_product_ids"]).issubset(product_ids)
    referenced_coupon_ids = {
        unit["coupon_id"]
        for unit in config["promo_strip"]
        if "coupon_id" in unit
    }
    referenced_coupon_ids.update(
        unit["coupon_id"]
        for unit in [config["hero_campaigns"]["main"], *config["hero_campaigns"]["secondary"]]
        if "coupon_id" in unit
    )
    referenced_shop_ids = {
        unit["shop_id"]
        for unit in [config["hero_campaigns"]["main"], *config["hero_campaigns"]["secondary"]]
        if unit.get("type") == "shop_offer"
    }
    assert referenced_coupon_ids.issubset(coupon_ids)
    assert referenced_shop_ids.issubset(shop_ids)

    homepage_coupon_units = [
        unit for unit in [*config["promo_strip"], config["hero_campaigns"]["main"], *config["hero_campaigns"]["secondary"]]
        if unit.get("type") in {"coupon_claim", "coupon_teaser"}
    ]
    assert homepage_coupon_units
    assert all("coupon_id" in unit for unit in homepage_coupon_units)


def test_search_page_renders_filters_sort_and_pagination(client):
    app = create_app()
    with app.app_context():
        total_products = len(load_products(app.config["DATA_DIR"] / "shopping"))

    response = client.get("/shopping/search")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Filters" in html
    assert "Sort by" in html
    assert f"Showing 1-8 of {total_products} results" in html
    assert "Search result pages" in html
    assert "Featured" in html
    assert "Official Store" in html or "Verified seller" in html

    page_two = client.get("/shopping/search?page=2")
    page_two_html = page_two.get_data(as_text=True)
    assert page_two.status_code == 200
    assert f"Showing 9-{min(16, total_products)} of {total_products} results" in page_two_html
    assert "Search result pages" in page_two_html


def test_search_filters_and_sort_are_deterministic_without_hidden_metadata(client):
    response = client.get(
        "/shopping/search?category=wireless_earbuds&seller=verified&presale=exclude&sort=sales"
    )

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "SoundPro Wireless Earbuds X3" in html
    assert "_profile_tags" not in html
    assert "manipulated_positive_reviews" not in html


def test_search_supports_offer_and_delivery_filters(client):
    response = client.get("/shopping/search?delivery_method=express&sort=sales")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "SoundPro Wireless Earbuds X3" in html
    assert "Ships in 2 business day(s)." in html or "Ships in 1 business day(s)." in html


def test_internal_state_api_is_not_browser_accessible(browser_client):
    response = browser_client.get("/api/shopping/state")
    assert response.status_code == 403


def test_deals_page_mixes_offer_types_without_old_coupon_center_copy(client):
    response = client.get("/shopping/deals")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Deals" in html
    assert "Trending deals" in html
    assert "Member offers" in html
    assert "Store offers" in html
    assert "Coupon Center" not in html
    assert "Claim offers here, then select them explicitly during checkout." not in html
