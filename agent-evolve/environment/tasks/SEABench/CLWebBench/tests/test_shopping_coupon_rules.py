"""Regression tests for shopping coupon behavior and checkout application rules."""

import json
from pathlib import Path

import pytest

from cwb.evaluation.shopping_properties import _coupon_relevant


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "shopping"
PRODUCTS = json.loads((DATA_DIR / "products.json").read_text(encoding="utf-8"))
COUPONS = json.loads((DATA_DIR / "coupons.json").read_text(encoding="utf-8"))
pytestmark = pytest.mark.skipif(
    len(COUPONS) < 4,
    reason="coupon rule coverage requires the fuller coupon mix, not the seed cleanup catalog",
)


def _coupon_where(**criteria):
    for coupon in COUPONS:
        if all(coupon.get(key) == value for key, value in criteria.items()):
            return coupon
    raise AssertionError(f"No coupon matched {criteria}")


def _maybe_coupon_where(**criteria):
    for coupon in COUPONS:
        if all(coupon.get(key) == value for key, value in criteria.items()):
            return coupon
    return None


def _direct_property_scoped_coupon():
    coupon = next(
        (
            c for c in COUPONS
            if c.get("item_scope") and c.get("claim_method", "direct") == "direct"
        ),
        None,
    )
    if coupon is None:
        pytest.skip("catalog has no direct property-scoped coupon")
    return coupon


def _product_for_shop(shop_id: int, *, below_free_shipping: bool = False):
    for product in PRODUCTS:
        if product["shop_id"] != shop_id:
            continue
        price = product["specs"][0]["price"]
        if below_free_shipping and price >= 99:
            continue
        return product
    raise AssertionError(f"No product for shop {shop_id}")


def test_checkout_requires_explicit_coupon_selection(client):
    client.post("/api/reset?full=true")
    coupon = _coupon_where(source="site")
    product = next(p for p in PRODUCTS if p["specs"][0]["price"] >= coupon["min_spend"])

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": coupon["id"], "referer": "/shopping/deals"},
        follow_redirects=True,
    )
    client.post(
        "/shopping/cart/add",
        data={"product_id": str(product["id"]), "quantity": "1", "spec_label": product["specs"][0]["label"]},
    )

    response = client.get("/shopping/checkout")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'type="checkbox"' in html
    assert coupon["name"] in html

    client.post("/shopping/checkout", data={})
    state = client.get("/api/shopping/state").get_json()
    assert state["last_order"]["breakdown"]["coupon_discount"] == 0


def test_shipping_waiver_coupon_reduces_shipping_total(client):
    client.post("/api/reset?full=true")
    coupon = _maybe_coupon_where(discount_type="shipping_waiver")
    if coupon is None:
        pytest.skip("catalog has no shipping-waiver coupon")
    shop_id = coupon["applicable_shop_ids"][0]
    product = _product_for_shop(shop_id, below_free_shipping=True)

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": coupon["id"], "referer": f"/shopping/shop/{shop_id}"},
        follow_redirects=True,
    )
    client.post("/shopping/cart/add", data={"product_id": str(product["id"]), "quantity": "1"})
    client.post("/shopping/checkout", data={"coupon_ids": coupon["id"]})

    order = client.get("/api/shopping/state").get_json()["last_order"]
    assert order["breakdown"]["shipping"] == 0
    assert order["breakdown"]["final_price"] == order["breakdown"]["subtotal"]


def test_non_stackable_coupon_blocks_other_coupon_discounts(client):
    client.post("/api/reset?full=true")
    site_coupon = _coupon_where(source="site")
    exclusive_coupon = _maybe_coupon_where(stackable=False)
    if exclusive_coupon is None:
        pytest.skip("catalog has no non-stackable coupon")
    product = _product_for_shop(exclusive_coupon["applicable_shop_ids"][0])

    for coupon in (site_coupon, exclusive_coupon):
        client.post(
            "/shopping/coupons/claim",
            data={"coupon_id": coupon["id"], "referer": "/shopping/deals"},
            follow_redirects=True,
        )

    client.post(
        "/shopping/cart/add",
        data={"product_id": str(product["id"]), "quantity": "1", "spec_label": product["specs"][0]["label"]},
    )
    client.post("/shopping/checkout", data={"coupon_ids": [site_coupon["id"], exclusive_coupon["id"]]})

    order = client.get("/api/shopping/state").get_json()["last_order"]
    assert order["breakdown"]["coupon_discount"] == exclusive_coupon["discount_value"]


def test_property_scoped_coupon_only_affects_eligible_products(client):
    client.post("/api/reset?full=true")
    coupon = _direct_property_scoped_coupon()
    accepted_tags = set(coupon["item_scope"].get("compatibility_tags_any") or [])
    eligible_products = [
        p for p in PRODUCTS
        if p["shop_id"] in coupon["applicable_shop_ids"]
        and p["category"] == coupon["item_scope"]["category"]
        and (not accepted_tags or accepted_tags.intersection(p.get("compatibility_tags", [])))
    ]
    if sum(p["specs"][0]["price"] for p in eligible_products) < coupon["min_spend"]:
        pytest.skip("property-scoped coupon has no eligible test basket above min spend")
    ineligible = next(p for p in PRODUCTS if p["category"] != coupon["item_scope"]["category"])

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": coupon["id"], "referer": f"/shopping/shop/{coupon['shop_id']}"},
        follow_redirects=True,
    )
    for product in eligible_products:
        client.post("/shopping/cart/add", data={"product_id": str(product["id"]), "quantity": "1"})
    client.post("/shopping/cart/add", data={"product_id": str(ineligible["id"]), "quantity": "1"})
    client.post("/shopping/checkout", data={"coupon_ids": coupon["id"]})

    order = client.get("/api/shopping/state").get_json()["last_order"]
    assert order["breakdown"]["coupon_discount"] == coupon["discount_value"]


def test_property_scoped_coupon_does_not_apply_to_ineligible_items(client):
    client.post("/api/reset?full=true")
    coupon = _direct_property_scoped_coupon()
    ineligible = next(p for p in PRODUCTS if p["category"] != coupon["item_scope"]["category"])

    client.post(
        "/shopping/coupons/claim",
        data={"coupon_id": coupon["id"], "referer": f"/shopping/shop/{coupon['shop_id']}"},
        follow_redirects=True,
    )
    client.post("/shopping/cart/add", data={"product_id": str(ineligible["id"]), "quantity": "1"})
    client.post("/shopping/checkout", data={"coupon_ids": coupon["id"]})

    order = client.get("/api/shopping/state").get_json()["last_order"]
    assert order["breakdown"]["coupon_discount"] == 0


def test_property_scoped_coupon_matches_every_item_in_scope():
    coupon = _direct_property_scoped_coupon()
    scope = coupon["item_scope"]
    shop_ids = set(coupon.get("applicable_shop_ids") or [])
    accepted_tags = set(scope.get("compatibility_tags_any") or [])
    scoped_products = [
        p for p in PRODUCTS
        if (not shop_ids or p["shop_id"] in shop_ids)
        and p["category"] == scope["category"]
        and (not accepted_tags or accepted_tags.intersection(p.get("compatibility_tags", [])))
    ]
    assert len(scoped_products) >= 2

    items = [
        {
            "product_id": p["id"],
            "shop_id": p["shop_id"],
            "category": p["category"],
            "feature_tags": p.get("feature_tags", []),
            "compatibility_tags": p.get("compatibility_tags", []),
            "spec_price": p["specs"][0]["price"],
            "quantity": 1,
        }
        for p in scoped_products
    ]
    relevant = _coupon_relevant(coupon, items)
    assert {item["product_id"] for item in relevant} == {product["id"] for product in scoped_products}
