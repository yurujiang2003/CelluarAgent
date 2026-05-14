"""Parity fuzz: new RuleBundle vs legacy ``compute_price_breakdown``.

For Phase 3 we'll swap the server's pricing engine over. Until then, the
contract is: for every legal cart + coupon combination built from the live
catalog, both engines must return *bit-identical* breakdown dicts.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import pytest

from cwb.ontology import build_rulebundle
from cwb.ontology.schema import load_default_catalog
from cwb.server.shopping.state import build_state_item, compute_price_breakdown


REPO_ROOT = Path(__file__).resolve().parents[1]
SHOPPING_DIR = REPO_ROOT / "data" / "shopping"
_PRODUCT_COUNT = len(json.loads((SHOPPING_DIR / "products.json").read_text(encoding="utf-8")))
pytestmark = pytest.mark.skipif(
    _PRODUCT_COUNT < 8,
    reason="pricing parity fuzz requires the full shopping catalog, not the seed cleanup catalog",
)


@pytest.fixture(scope="module")
def catalog():
    products, shops, coupons = load_default_catalog(SHOPPING_DIR)
    return products, shops, coupons


@pytest.fixture(scope="module")
def bundle(catalog):
    _, shops, coupons = catalog
    return build_rulebundle(shops, coupons)


@pytest.fixture(scope="module")
def shop_map(catalog):
    _, shops, _ = catalog
    return {s["id"]: s for s in shops}


def _cart(products, shops, sampled_product_ids, quantities):
    shop_map = {s["id"]: s for s in shops}
    prod_map = {p["id"]: p for p in products}
    items = []
    for pid, qty in zip(sampled_product_ids, quantities):
        prod = prod_map[pid]
        shop = shop_map[prod["shop_id"]]
        items.append(
            build_state_item(prod, shop_name=shop.get("name", ""), quantity=qty)
        )
    return items


def test_empty_cart_parity(bundle, shop_map):
    legacy = compute_price_breakdown([], shop_map, [])
    new = bundle.compute_breakdown([], shop_map, [])
    assert legacy == new


@pytest.mark.parametrize("seed", list(range(30)))
def test_random_cart_parity(catalog, bundle, shop_map, seed):
    products, shops, coupons = catalog
    rng = random.Random(1000 + seed)

    n = rng.randint(1, 5)
    pids = [rng.choice(products)["id"] for _ in range(n)]
    qty = [rng.randint(1, 3) for _ in range(n)]
    items = _cart(products, shops, pids, qty)

    # Pick 0..3 coupons at random (mirroring what a real shopper might try).
    num_coupons = rng.randint(0, min(3, len(coupons)))
    coupon_ids = [c["id"] for c in rng.sample(coupons, num_coupons)] if num_coupons else []
    coupon_dicts = [c for c in coupons if c["id"] in coupon_ids]

    legacy = compute_price_breakdown(items, shop_map, coupon_dicts)
    new = bundle.compute_breakdown(items, shop_map, coupon_ids)
    assert legacy == new, (
        f"parity broke for seed={seed}: "
        f"items={[(i['product_id'], i['quantity']) for i in items]} coupons={coupon_ids}"
    )


def test_every_site_coupon_alone_parity(catalog, bundle, shop_map):
    """Exhaustive parity for every single-coupon application over a fixed cart."""
    products, shops, coupons = catalog
    items = _cart(products, shops, [products[0]["id"], products[5]["id"]], [1, 2])
    for coupon in coupons:
        legacy = compute_price_breakdown(items, shop_map, [coupon])
        new = bundle.compute_breakdown(items, shop_map, [coupon["id"]])
        assert legacy == new, f"coupon {coupon['id']} parity broke"


def test_non_stackable_pairs_parity(catalog, bundle, shop_map):
    products, shops, coupons = catalog
    items = _cart(products, shops, [products[2]["id"], products[7]["id"]], [1, 1])
    coupon_pairs = list(itertools.combinations(coupons[:4], 2))
    for a, b in coupon_pairs:
        legacy = compute_price_breakdown(items, shop_map, [a, b])
        new = bundle.compute_breakdown(items, shop_map, [a["id"], b["id"]])
        assert legacy == new, f"pair {a['id']}+{b['id']} parity broke"


def test_rulebundle_covers_every_coupon_and_promo(catalog, bundle):
    _, shops, coupons = catalog
    coupon_rule_ids = {r.id for r in bundle.of_kind("coupon") if False}  # sanity: enum
    # real check: every coupon id is present as a rule
    for coupon in coupons:
        assert coupon["id"] in bundle.rules, f"coupon {coupon['id']} missing from RuleBundle"
    expected_promos = sum(
        1
        for shop in shops
        for promo in shop.get("promotions") or []
        if promo.get("type") == "full_reduction"
    )
    actual_promos = sum(
        1 for r in bundle.rules.values() if r.kind.value == "shop_promotion"
    )
    assert expected_promos == actual_promos
