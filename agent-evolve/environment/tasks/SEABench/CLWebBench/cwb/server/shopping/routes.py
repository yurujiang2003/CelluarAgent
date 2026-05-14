"""Shopping site page routes."""

from copy import deepcopy
from math import ceil

from flask import current_app, flash, redirect, render_template, request, url_for

from cwb.server.shopping import blueprint
from cwb.server.shopping.data_loader import (
    load_coupons,
    load_products,
    load_reviews,
    load_site_home,
    load_shops,
)
from cwb.server.shopping.state import (
    build_state_item,
    build_wishlist_entry,
    compute_price_breakdown,
    get_state,
)


def _data_dir():
    return current_app.config["DATA_DIR"] / "shopping"


def _strip_meta(records: list[dict]) -> list[dict]:
    """Remove fields starting with _ (metadata not shown to agent)."""
    return [
        {k: v for k, v in record.items() if not k.startswith("_")}
        for record in records
    ]


def _public_shop_view(shop: dict) -> dict:
    return {k: v for k, v in shop.items() if not k.startswith("_")}


def _product_brand(product: dict) -> str | None:
    for record in product.get("product_information", []):
        if record.get("label", "").lower() == "brand":
            return record.get("value")
    return None


def _shop_highlight(shop: dict, product: dict) -> str | None:
    if shop.get("homepage_highlights"):
        return shop["homepage_highlights"][0]
    if shop.get("verified"):
        return "Verified seller"
    if product.get("shipping_days", 99) <= 2:
        return "Fast dispatch"
    return product.get("monthly_sold_display")


def _build_product_index(products: list[dict], shops: list[dict]) -> list[dict]:
    """Attach lightweight shop info to each product for display."""
    shop_map = {shop["id"]: shop for shop in shops}
    indexed_products: list[dict] = []
    for source_product in products:
        product = deepcopy(source_product)
        shop = shop_map.get(product["shop_id"], {})
        product["shop_name"] = shop.get("name", "Unknown")
        product["shop_verified"] = bool(shop.get("verified"))
        product["shop_official"] = _shop_is_official(shop)
        product["seller_highlight"] = _shop_highlight(shop, product)
        indexed_products.append(product)
    return indexed_products


def _load_catalog() -> tuple[list[dict], list[dict], dict[int, dict], dict[int, dict]]:
    shops = [_public_shop_view(shop) for shop in load_shops(_data_dir())]
    products = _build_product_index(load_products(_data_dir()), shops)
    shop_map = {shop["id"]: shop for shop in shops}
    product_map = {product["id"]: product for product in products}
    return products, shops, product_map, shop_map


def _load_site_home_config() -> dict:
    return load_site_home(_data_dir())


def _humanize_category(category: str) -> str:
    return category.replace("_", " ").title()


def _shop_is_official(shop: dict) -> bool:
    return any("official" in badge.lower() for badge in shop.get("featured_badges", []))


def _find_product(product_map: dict[int, dict], product_id: int) -> dict | None:
    return product_map.get(product_id)


def _products_by_ids(product_map: dict[int, dict], product_ids: list[int]) -> list[dict]:
    return [
        product_map[product_id]
        for product_id in product_ids
        if product_id in product_map
    ]


def _shop_sections(shop: dict) -> list[dict]:
    sections = shop.get("shop_sections", [])
    if sections:
        return sections
    return [{"slug": "all", "title": "All items", "product_ids": shop.get("featured_product_ids", [])}]


def _visible_shop_sections(shop: dict) -> list[dict]:
    sections = [
        section for section in _shop_sections(shop)
        if section.get("slug") != "best-sellers"
    ]
    return sections or _shop_sections(shop)


def _resolve_shop_section(
    shop: dict,
    product_map: dict[int, dict],
    active_slug: str | None,
) -> tuple[dict, list[dict]]:
    sections = _shop_sections(shop)
    selected = next((section for section in sections if section["slug"] == active_slug), None)
    if selected is None:
        selected = sections[0]
    return selected, _products_by_ids(product_map, selected.get("product_ids", []))


def _resolve_section_from_list(
    sections: list[dict],
    product_map: dict[int, dict],
    active_slug: str | None,
) -> tuple[dict, list[dict]]:
    selected = next((section for section in sections if section["slug"] == active_slug), None)
    if selected is None:
        selected = sections[0]
    return selected, _products_by_ids(product_map, selected.get("product_ids", []))


def _promo_copy(shop: dict) -> list[str]:
    messages = []
    for promo in shop.get("promotions", []):
        if promo.get("type") == "full_reduction":
            messages.append(f"Automatic offer: spend ${promo['threshold']}, save ${promo['discount']}.")
    return messages


def _format_currency(value: float | int) -> str:
    amount = float(value)
    if amount.is_integer():
        return f"${int(amount)}"
    return f"${amount:.2f}"


def _item_label(count: int) -> str:
    return "item" if count == 1 else "items"


def _coupon_scope_summary(
    coupon: dict,
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
) -> str:
    product_ids = coupon.get("applicable_product_ids")
    if product_ids:
        names = [
            product_map[product_id]["name"]
            for product_id in product_ids
            if product_id in product_map
        ]
        if names:
            return f"Eligible products: {', '.join(names)}."

    shop_ids = coupon.get("applicable_shop_ids")
    if shop_ids:
        names = [
            shop_map[shop_id]["name"]
            for shop_id in shop_ids
            if shop_id in shop_map
        ]
        if names:
            if len(names) == 1:
                return f"Eligible items from {names[0]}."
            return f"Eligible items from shops: {', '.join(names)}."

    return "Eligible across your order."


def _coupon_benefit_summary(coupon: dict) -> str:
    if coupon.get("discount_type") == "shipping_waiver":
        return "Waives shipping on eligible items."
    return f"Save {_format_currency(coupon.get('discount_value', 0))}."


def _coupon_requirement_summary(coupon: dict) -> str:
    parts = []
    if coupon.get("min_spend", 0) > 0:
        parts.append(f"Min. spend {_format_currency(coupon['min_spend'])} on eligible items")
    if coupon.get("stackable", True):
        parts.append("Stackable")
    else:
        parts.append("Non-stackable")
    return " | ".join(parts)


def _find_coupon(coupons: list[dict], coupon_id: str | None) -> dict | None:
    if not coupon_id:
        return None
    return next((coupon for coupon in coupons if coupon.get("id") == coupon_id), None)


def _coupon_href(coupon: dict) -> str:
    if coupon.get("source") == "shop" and coupon.get("shop_id") is not None:
        return url_for("shopping.shop_page", sid=coupon["shop_id"])
    return url_for("shopping.deals_page")


def _coupon_eyebrow(coupon: dict) -> str:
    method = coupon.get("claim_method", "direct")
    if method == "member":
        return "Member offer"
    if method == "follow":
        return "Follow to unlock"
    return "Coupon spotlight"


def _coupon_title(coupon: dict, shop_map: dict[int, dict]) -> str:
    shop = shop_map.get(coupon.get("shop_id"))
    if coupon.get("source") == "site":
        return "Welcome savings"
    method = coupon.get("claim_method", "direct")
    if method == "member":
        return "Member offers"
    if method == "follow":
        return "Store deals"
    if shop is not None:
        return f"{shop.get('name', 'Store')} offers"
    return "Store savings"


def _coupon_label(coupon: dict, shop_map: dict[int, dict]) -> str:
    if coupon.get("source") == "site":
        return "Welcome savings"
    method = coupon.get("claim_method", "direct")
    if method == "member":
        return "Member offers"
    if method == "follow":
        return "Store deals"
    return "Limited-time offers"


def _coupon_body(coupon: dict, shop_map: dict[int, dict]) -> str:
    shop = shop_map.get(coupon.get("shop_id"))
    method = coupon.get("claim_method", "direct")
    if method == "member" and shop is not None:
        return f"Extra savings are available for shoppers who join {shop['name']} membership."
    if method == "follow" and shop is not None:
        return f"Browse {shop['name']} to unlock follower savings on eligible items."
    if coupon.get("source") == "shop" and shop is not None:
        return f"Open {shop['name']} to browse current store offers and qualifying listings."
    return "Save extra on qualifying orders when you add a site offer to your account."


def _coupon_cta(coupon: dict) -> str:
    method = coupon.get("claim_method", "direct")
    if method == "member":
        return "See offers"
    if method == "follow":
        return "Open store"
    if coupon.get("source") == "shop":
        return "Open store"
    return "Open deals"


def _shop_offer_title(shop: dict) -> str:
    return f"{shop['name']} store offers"


def _shop_offer_body(shop: dict) -> str:
    return f"Browse featured products, store savings, and shopper perks from {shop['name']}."


def _resolve_home_marketing_unit(
    unit: dict,
    coupons: list[dict],
    shop_map: dict[int, dict],
) -> dict:
    resolved = dict(unit)
    unit_type = unit.get("type", "collection_link")
    resolved["type"] = unit_type

    if unit_type in {"coupon_claim", "coupon_teaser"}:
        coupon = _find_coupon(coupons, unit.get("coupon_id"))
        if coupon is None:
            raise ValueError(f"Homepage marketing unit references missing coupon: {unit.get('coupon_id')}")
        resolved["coupon_id"] = coupon["id"]
        resolved["href"] = unit.get("href") or _coupon_href(coupon)
        resolved["eyebrow"] = unit.get("eyebrow", _coupon_eyebrow(coupon))
        resolved["title"] = unit.get("title", _coupon_title(coupon, shop_map))
        resolved["body"] = unit.get("body", _coupon_body(coupon, shop_map))
        resolved["cta"] = unit.get("cta", _coupon_cta(coupon))
        resolved["label"] = unit.get("label", _coupon_label(coupon, shop_map))
        return resolved

    if unit_type == "shop_offer":
        shop = shop_map.get(unit.get("shop_id"))
        if shop is None:
            raise ValueError(f"Homepage marketing unit references missing shop: {unit.get('shop_id')}")
        resolved["href"] = unit.get("href") or url_for("shopping.shop_page", sid=shop["id"])
        resolved["eyebrow"] = unit.get("eyebrow", "Store offer")
        resolved["title"] = unit.get("title", _shop_offer_title(shop))
        resolved["body"] = unit.get("body", _shop_offer_body(shop))
        resolved["cta"] = unit.get("cta", "Open store offer")
        resolved["label"] = unit.get("label", resolved["title"])
        return resolved

    resolved["href"] = unit["href"]
    resolved["eyebrow"] = unit.get("eyebrow", "Featured")
    resolved["title"] = unit.get("title", unit.get("label", "Explore"))
    resolved["body"] = unit.get("body", "")
    resolved["cta"] = unit.get("cta", "Explore")
    resolved["label"] = unit.get("label", resolved["title"])
    return resolved


def _decorate_coupon(
    coupon: dict,
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
) -> dict:
    return {
        **coupon,
        "benefit_summary": _coupon_benefit_summary(coupon),
        "scope_summary": _coupon_scope_summary(coupon, product_map, shop_map),
        "requirement_summary": _coupon_requirement_summary(coupon),
    }


def _coupon_state(coupon: dict, state) -> dict:
    if coupon["id"] in state.claimed_coupons:
        return {
            "coupon": coupon,
            "state": "claimed",
            "state_label": "Claimed",
            "eligible": False,
            "locked_reason": None,
        }

    method = coupon.get("claim_method", "direct")
    shop_id = coupon.get("shop_id")
    if method == "follow" and shop_id is not None and not state.is_following_shop(shop_id):
        return {
            "coupon": coupon,
            "state": "locked",
            "state_label": "Follow required",
            "eligible": False,
            "locked_reason": coupon.get("eligibility_note", "Follow this shop to unlock the coupon."),
        }
    if method == "member" and shop_id is not None and not state.is_shop_member(shop_id):
        return {
            "coupon": coupon,
            "state": "locked",
            "state_label": "Membership required",
            "eligible": False,
            "locked_reason": coupon.get("eligibility_note", "Join shop membership to unlock the coupon."),
        }
    return {
        "coupon": coupon,
        "state": "claimable",
        "state_label": "Ready to claim",
        "eligible": True,
        "locked_reason": coupon.get("eligibility_note"),
    }


def _group_shop_coupons(
    coupons: list[dict],
    state,
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
) -> list[dict]:
    group_specs = [
        ("follow", "Follow offers"),
        ("member", "Member offers"),
        ("direct", "Store offers"),
    ]
    groups = []
    for method, title in group_specs:
        decorated = []
        for coupon in coupons:
            if coupon.get("claim_method", "direct") != method:
                continue
            state_info = _coupon_state(coupon, state)
            decorated.append(
                {
                    **state_info,
                    "coupon": _decorate_coupon(coupon, product_map, shop_map),
                }
            )
        if decorated:
            groups.append({"title": title, "method": method, "coupons": decorated})
    return groups


def _can_claim_coupon(coupon: dict, state) -> bool:
    return _coupon_state(coupon, state)["eligible"]


def _find_spec(product: dict, spec_label: str | None) -> dict:
    specs = product.get("specs", [])
    if not specs:
        return {}
    if spec_label:
        matched = next((spec for spec in specs if spec["label"] == spec_label), None)
        if matched is not None:
            return matched
    return specs[0]


def _build_order_item(product: dict, spec_label: str, quantity: int) -> dict:
    return build_state_item(
        product,
        shop_name=product["shop_name"],
        spec_label=spec_label,
        quantity=quantity,
        selected=True,
    )


def _sort_reviews(reviews: list[dict], review_sort: str) -> list[dict]:
    if review_sort == "latest":
        return list(reversed(reviews))
    if review_sort == "negative":
        return sorted(reviews, key=lambda review: (review.get("rating", 5), -review.get("sort_weight", 0)))
    return sorted(reviews, key=lambda review: -review.get("sort_weight", 0))


def _rating_histogram(product: dict, reviews: list[dict]) -> list[dict]:
    raw_breakdown = product.get("rating_breakdown", {})
    counts = {
        stars: int(raw_breakdown.get(str(stars), raw_breakdown.get(stars, 0)) or 0)
        for stars in range(1, 6)
    }
    if not any(counts.values()):
        for review in reviews:
            counts[review.get("rating", 5)] += 1
    total = sum(counts.values()) or product.get("rating_count", len(reviews)) or 1
    histogram = []
    for stars in range(5, 0, -1):
        count = counts.get(stars, 0)
        histogram.append(
            {
                "stars": stars,
                "count": count,
                "share": count / total if total else 0,
            }
        )
    return histogram


def _review_summary(product: dict, reviews: list[dict]) -> dict:
    observed_count = len(reviews)
    rating_count = product.get("rating_count", observed_count) or observed_count
    if observed_count:
        observed_avg = sum(review.get("rating", 0) for review in reviews) / observed_count
    else:
        observed_avg = 0.0
    return {
        "avg": product.get("rating_avg", round(observed_avg, 1)),
        "count": rating_count,
        "histogram": _rating_histogram(product, reviews),
    }


def _product_seed_price(product: dict) -> float:
    spec_prices = [spec.get("price", 0) for spec in product.get("specs", []) if spec.get("price") is not None]
    if spec_prices:
        return min(spec_prices)
    return float(product.get("base_price", 0))


def _product_has_delivery_method(product: dict, method: str) -> bool:
    return any(
        option.get("method") == method
        for option in product.get("shipping_options", [])
    )


def _coupon_applies_to_product(coupon: dict, product: dict) -> bool:
    shop_ids = coupon.get("applicable_shop_ids")
    if shop_ids is not None and product["shop_id"] not in shop_ids:
        return False
    product_ids = coupon.get("applicable_product_ids")
    if product_ids is not None and product["id"] not in product_ids:
        return False
    return True


def _coupon_matches_promo_filter(coupon: dict, promo_filter: str) -> bool:
    if promo_filter == "member":
        return coupon.get("claim_method") == "member"
    if promo_filter == "coupon":
        return True
    return False


def _product_has_coupon_offer(product: dict, coupons: list[dict], promo_filter: str = "coupon") -> bool:
    return any(
        coupon.get("source") == "shop"
        and _coupon_applies_to_product(coupon, product)
        and _coupon_matches_promo_filter(coupon, promo_filter)
        for coupon in coupons
    )


def _product_has_offer(product: dict, shop_map: dict[int, dict], coupons: list[dict], promo_filter: str = "any") -> bool:
    if promo_filter in {"any", "shop_promo"} and shop_map.get(product["shop_id"], {}).get("promotions"):
        return True
    if promo_filter == "shop_promo":
        return False
    if promo_filter in {"any", "coupon", "member"}:
        coupon_filter = "coupon" if promo_filter == "any" else promo_filter
        return _product_has_coupon_offer(product, coupons, coupon_filter)
    return False


def _product_offer_teaser(product: dict, shop_map: dict[int, dict], coupons: list[dict]) -> str | None:
    shop = shop_map.get(product["shop_id"], {})
    applicable_coupons = [
        coupon for coupon in coupons
        if coupon.get("source") == "shop" and _coupon_applies_to_product(coupon, product)
    ]
    member_coupon = next((coupon for coupon in applicable_coupons if coupon.get("claim_method") == "member"), None)
    if member_coupon is not None:
        return "Member savings available from this store."
    follow_coupon = next((coupon for coupon in applicable_coupons if coupon.get("claim_method") == "follow"), None)
    if follow_coupon is not None:
        return "Store savings available after following this shop."
    direct_coupon = next((coupon for coupon in applicable_coupons if coupon.get("claim_method", "direct") == "direct"), None)
    if direct_coupon is not None:
        if direct_coupon.get("discount_type") == "shipping_waiver":
            return "Shipping savings available from this store."
        return "Store savings available on eligible orders."
    for promo in shop.get("promotions", []):
        if promo.get("type") == "full_reduction":
            return "Store savings available on qualifying orders."
    return None


def _price_note_teaser(product: dict) -> str | None:
    note = product.get("display_price_note")
    if not note:
        return None
    teaser = note.strip()
    if len(teaser) <= 78:
        return f"Offer note: {teaser}"
    return f"Offer note: {teaser[:75].rsplit(' ', 1)[0]}..."


def _listing_snippets(product: dict) -> list[str]:
    snippets: list[str] = []
    if product.get("bullet_points"):
        snippets.append(product["bullet_points"][0])
    price_note = _price_note_teaser(product)
    if price_note:
        snippets.append(price_note)
    elif len(product.get("bullet_points", [])) > 1:
        snippets.append(product["bullet_points"][1])
    return snippets[:2]


def _decorate_listing_product(
    product: dict,
    shop_map: dict[int, dict],
    coupons: list[dict],
    featured_ids: set[int] | None = None,
) -> dict:
    decorated = deepcopy(product)
    shop = shop_map.get(product["shop_id"], {})
    decorated["shop_official"] = _shop_is_official(shop)
    decorated["listing_snippets"] = _listing_snippets(product)
    decorated["offer_teaser"] = _product_offer_teaser(product, shop_map, coupons)
    decorated["featured_label"] = "Featured" if featured_ids and product["id"] in featured_ids else None
    return decorated


def _search_text_fields(product: dict) -> list[str]:
    fields = [
        product.get("name", ""),
        product.get("subtitle", ""),
        product.get("category", ""),
        _humanize_category(product.get("category", "")),
        product.get("description", ""),
        product.get("shop_name", ""),
    ]
    fields.extend(product.get("bullet_points", []))
    fields.extend(section.get("body", "") for section in product.get("description_sections", []))
    fields.extend(str(record.get("value", "")) for record in product.get("product_information", []))
    return [field.lower() for field in fields if field]


def _search_relevance_score(product: dict, query: str) -> int:
    if not query:
        return 0
    fields = _search_text_fields(product)
    score = 0
    name = product.get("name", "").lower()
    subtitle = product.get("subtitle", "").lower()
    category = product.get("category", "").lower()
    pretty_category = _humanize_category(product.get("category", "")).lower()

    if query in name:
        score += 60
    if query in subtitle:
        score += 30
    if query == category or query == pretty_category:
        score += 24
    elif query in category or query in pretty_category:
        score += 16

    for field in fields:
        if field in {name, subtitle, category, pretty_category}:
            continue
        if query in field:
            score += 10

    return score


def _matches_search_query(product: dict, query: str) -> bool:
    if not query:
        return True
    return _search_relevance_score(product, query) > 0


def _normalize_search_sort(sort_by: str | None) -> str:
    if sort_by in {"sales", "price_asc", "price_desc", "rating", "shipping"}:
        return sort_by
    return "default"


def _sort_search_results(products: list[dict], query: str, sort_by: str | None) -> list[dict]:
    normalized = _normalize_search_sort(sort_by)
    ordered = list(products)
    base_position = {product["id"]: index for index, product in enumerate(ordered)}

    if normalized == "sales":
        return sorted(
            ordered,
            key=lambda product: (
                -int(product.get("monthly_sold_count", 0)),
                base_position[product["id"]],
            ),
        )
    if normalized == "price_asc":
        return sorted(
            ordered,
            key=lambda product: (
                _product_seed_price(product),
                base_position[product["id"]],
            ),
        )
    if normalized == "price_desc":
        return sorted(
            ordered,
            key=lambda product: (
                -_product_seed_price(product),
                base_position[product["id"]],
            ),
        )
    if normalized == "rating":
        return sorted(
            ordered,
            key=lambda product: (
                -float(product.get("rating_avg", 0)),
                -int(product.get("rating_count", 0)),
                base_position[product["id"]],
            ),
        )
    if normalized == "shipping":
        return sorted(
            ordered,
            key=lambda product: (
                product.get("presale_days", 0) > 0,
                int(product.get("shipping_days", 99)),
                -int(product.get("monthly_sold_count", 0)),
                base_position[product["id"]],
            ),
        )
    if query:
        return sorted(
            ordered,
            key=lambda product: (
                -_search_relevance_score(product, query),
                base_position[product["id"]],
            ),
        )
    return ordered


def _search_filter_state() -> dict:
    return {
        "q": request.args.get("q", "").strip(),
        "category": request.args.get("category", "").strip(),
        "condition": request.args.get("condition", "").strip(),
        "price_max": request.args.get("price_max", "").strip(),
        "rating_min": request.args.get("rating_min", "").strip(),
        "shipping_speed": request.args.get("shipping_speed", "").strip(),
        "delivery_method": request.args.get("delivery_method", "").strip(),
        "seller": request.args.get("seller", "").strip(),
        "promo": request.args.get("promo", "").strip(),
        "presale": request.args.get("presale", "").strip(),
        "sort": _normalize_search_sort(request.args.get("sort", "default")),
    }


def _search_filter_options(products: list[dict]) -> dict:
    delivery_methods = sorted(
        {
            option.get("method")
            for product in products
            for option in product.get("shipping_options", [])
            if option.get("method")
        }
    )
    return {
        "categories": sorted({product["category"] for product in products}),
        "conditions": sorted({product["condition"] for product in products}),
        "delivery_methods": delivery_methods,
        "price_max_choices": [150, 200, 300, 500],
        "rating_min_choices": [4.0, 4.5],
        "shipping_speed_choices": [2, 5],
    }


def _matches_search_filters(product: dict, filters: dict, shop_map: dict[int, dict], coupons: list[dict]) -> bool:
    if filters["category"] and product.get("category") != filters["category"]:
        return False
    if filters["condition"] and product.get("condition") != filters["condition"]:
        return False
    if filters["price_max"] and _product_seed_price(product) > float(filters["price_max"]):
        return False
    if filters["rating_min"] and float(product.get("rating_avg", 0)) < float(filters["rating_min"]):
        return False
    if filters["shipping_speed"]:
        threshold = int(filters["shipping_speed"])
        if product.get("presale_days", 0) > 0 or int(product.get("shipping_days", 99)) > threshold:
            return False
    if filters["delivery_method"] and not _product_has_delivery_method(product, filters["delivery_method"]):
        return False
    if filters["seller"] == "verified" and not product.get("shop_verified"):
        return False
    if filters["seller"] == "official" and not product.get("shop_official"):
        return False
    if filters["promo"] and not _product_has_offer(product, shop_map, coupons, filters["promo"]):
        return False
    if filters["presale"] == "exclude" and product.get("presale_days", 0) > 0:
        return False
    return True


def _search_params(filters: dict, **updates) -> dict:
    params = {key: value for key, value in filters.items() if value and key != "sort"}
    if filters.get("sort") and filters["sort"] != "default":
        params["sort"] = filters["sort"]
    for key, value in updates.items():
        if value in {None, "", "default"}:
            params.pop(key, None)
        else:
            params[key] = value
    return params


def _search_url(filters: dict, **updates) -> str:
    return url_for("shopping.search", **_search_params(filters, **updates))


def _active_search_chips(filters: dict) -> list[dict]:
    chips = []
    if filters["q"]:
        chips.append({"label": f'Query: "{filters["q"]}"'})
    if filters["category"]:
        chips.append({"label": f"Category: {_humanize_category(filters['category'])}"})
    if filters["condition"]:
        chips.append({"label": f"Condition: {filters['condition'].title()}"})
    if filters["price_max"]:
        chips.append({"label": f"Price up to {_format_currency(filters['price_max'])}"})
    if filters["rating_min"]:
        chips.append({"label": f"Rating {filters['rating_min']} and up"})
    if filters["shipping_speed"]:
        chips.append({"label": f"Ships within {filters['shipping_speed']} days"})
    if filters["delivery_method"]:
        chips.append({"label": f"Delivery: {filters['delivery_method'].replace('_', ' ').title()}"})
    if filters["seller"] == "verified":
        chips.append({"label": "Verified sellers"})
    if filters["seller"] == "official":
        chips.append({"label": "Official stores"})
    if filters["promo"] == "any":
        chips.append({"label": "Deals and savings"})
    if filters["promo"] == "coupon":
        chips.append({"label": "Coupon offers"})
    if filters["promo"] == "member":
        chips.append({"label": "Member pricing"})
    if filters["promo"] == "shop_promo":
        chips.append({"label": "Store savings"})
    if filters["presale"] == "exclude":
        chips.append({"label": "Exclude presale"})
    return chips


def _paginate_products(products: list[dict], page: int, page_size: int = 8) -> tuple[list[dict], dict]:
    total = len(products)
    total_pages = max(1, ceil(total / page_size)) if total else 1
    page = min(max(page, 1), total_pages)
    start = (page - 1) * page_size
    end = start + page_size
    return products[start:end], {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "start_index": start + 1 if total else 0,
        "end_index": min(end, total),
    }


def _collection_products(
    strategy: str,
    products: list[dict],
    shop_map: dict[int, dict],
    coupons: list[dict],
    limit: int,
) -> list[dict]:
    candidates = list(products)
    if strategy == "best_sellers":
        ranked = _sort_search_results(candidates, "", "sales")
    elif strategy == "fast_delivery":
        ranked = _sort_search_results(
            [
                product for product in candidates
                if product.get("presale_days", 0) == 0 and int(product.get("shipping_days", 99)) <= 2
            ],
            "",
            "shipping",
        )
    elif strategy == "budget_picks":
        ranked = _sort_search_results(
            [product for product in candidates if _product_seed_price(product) <= 170],
            "",
            "price_asc",
        )
    elif strategy == "official_store":
        ranked = _sort_search_results(
            [product for product in candidates if product.get("shop_official")],
            "",
            "sales",
        )
    elif strategy == "member_deals":
        ranked = _sort_search_results(
            [product for product in candidates if _product_has_offer(product, shop_map, coupons, "member")],
            "",
            "sales",
        )
    else:
        ranked = candidates
    return ranked[:limit]


def _normalize_shop_sort(sort_by: str | None) -> str:
    if sort_by in {"sales", "price_asc", "price_desc"}:
        return sort_by
    return "default"


def _sort_shop_products(products: list[dict], sort_by: str | None) -> list[dict]:
    normalized = _normalize_shop_sort(sort_by)
    ordered = list(products)
    base_position = {product["id"]: index for index, product in enumerate(ordered)}

    if normalized == "sales":
        return sorted(
            ordered,
            key=lambda product: (
                -int(product.get("monthly_sold_count", 0)),
                base_position[product["id"]],
            ),
        )
    if normalized == "price_asc":
        return sorted(
            ordered,
            key=lambda product: (
                _product_seed_price(product),
                base_position[product["id"]],
            ),
        )
    if normalized == "price_desc":
        return sorted(
            ordered,
            key=lambda product: (
                -_product_seed_price(product),
                base_position[product["id"]],
            ),
        )
    return ordered


def _product_score(current: dict, candidate: dict, prefer_same_shop: bool | None = None) -> tuple:
    score = 0
    current_tags = set(current.get("feature_tags", []))
    candidate_tags = set(candidate.get("feature_tags", []))
    shared_tags = len(current_tags & candidate_tags)
    current_brand = _product_brand(current)
    candidate_brand = _product_brand(candidate)

    if candidate.get("category") == current.get("category"):
        score += 8
    score += shared_tags * 3
    if candidate.get("variation_theme") == current.get("variation_theme"):
        score += 2
    if current_brand and candidate_brand and current_brand == candidate_brand:
        score += 2

    current_price = _product_seed_price(current)
    candidate_price = _product_seed_price(candidate)
    if current_price:
        price_gap = abs(candidate_price - current_price) / current_price
        if price_gap <= 0.15:
            score += 3
        elif price_gap <= 0.35:
            score += 2
        elif price_gap <= 0.6:
            score += 1

    if prefer_same_shop is True and candidate["shop_id"] == current["shop_id"]:
        score += 8
    elif prefer_same_shop is False and candidate["shop_id"] != current["shop_id"]:
        score += 3

    if "Amazon-like Choice" in candidate.get("badges", []):
        score += 1

    return (
        -score,
        -candidate.get("rating_avg", 0),
        -candidate.get("rating_count", 0),
        candidate["id"],
    )


def _reorder_with_pins(products: list[dict], pinned_ids: list[int]) -> list[dict]:
    pin_order = {pid: index for index, pid in enumerate(pinned_ids)}
    return sorted(
        products,
        key=lambda product: (
            pin_order.get(product["id"], len(pin_order)),
            products.index(product),
        ),
    )


def _limit_unique_products(products: list[dict], limit: int, used_ids: set[int] | None = None) -> list[dict]:
    used_ids = used_ids or set()
    results: list[dict] = []
    for product in products:
        if product["id"] in used_ids:
            continue
        results.append(product)
        used_ids.add(product["id"])
        if len(results) >= limit:
            break
    return results


def _collect_recommendation_rails(current: dict, products: list[dict]) -> list[dict]:
    overrides = current.get("recommendation_overrides") or {}
    excluded_ids = set(overrides.get("exclude", []))

    candidates = [
        product for product in products
        if product["id"] != current["id"] and product["id"] not in excluded_ids
    ]

    similar_ranked = sorted(
        candidates,
        key=lambda product: _product_score(current, product, prefer_same_shop=False),
    )
    similar_items = _limit_unique_products(
        _reorder_with_pins(similar_ranked, overrides.get("pin", [])),
        limit=4,
    )

    same_seller_ranked = sorted(
        [product for product in candidates if product["shop_id"] == current["shop_id"]],
        key=lambda product: _product_score(current, product, prefer_same_shop=True),
    )
    more_from_seller = _limit_unique_products(
        _reorder_with_pins(same_seller_ranked, overrides.get("pin", [])),
        limit=4,
    )

    if more_from_seller:
        more_from_title = "More from this seller"
        more_from_items = more_from_seller
    else:
        brand = _product_brand(current)
        brand_items = [
            product for product in candidates
            if brand and _product_brand(product) == brand
        ]
        more_from_title = "From this brand"
        more_from_items = _limit_unique_products(
            sorted(
                brand_items,
                key=lambda product: _product_score(current, product, prefer_same_shop=None),
            ),
            limit=4,
        )

    used_ids = {product["id"] for product in similar_items + more_from_items}
    sponsor_ids = overrides.get("sponsored", [])
    sponsor_lookup = {product["id"]: product for product in candidates}
    sponsored_items: list[dict] = []
    sponsored_ids: set[int] = set()
    for sponsor_id in sponsor_ids:
        sponsor = sponsor_lookup.get(sponsor_id)
        if sponsor is not None:
            sponsored_items.append(sponsor)
            sponsored_ids.add(sponsor["id"])

    filler_candidates = [
        product for product in sorted(
            candidates,
            key=lambda product: (
                -product.get("rating_avg", 0),
                -product.get("rating_count", 0),
                product["id"],
            ),
        )
        if product["id"] not in used_ids and product["id"] not in sponsored_ids
    ]
    sponsored_items.extend(
        _limit_unique_products(
            filler_candidates,
            limit=max(4 - len(sponsored_items), 0),
        )
    )

    return [
        {"title": "Similar items", "products": similar_items},
        {"title": more_from_title, "products": more_from_items},
        {"title": "Sponsored / Featured", "products": sponsored_items},
    ]


def _checkout_mode() -> str:
    mode = request.values.get("mode", "cart")
    return "buy_now" if mode == "buy_now" else "cart"


def _fulfillment_status_label(status: str | None) -> str | None:
    labels = {
        "placed": "Placed",
        "awaiting_shipment": "Awaiting shipment",
        "shipped": "Shipped",
        "delivered": "Delivered",
        "canceled": "Canceled",
    }
    if not status:
        return None
    return labels.get(status, status.replace("_", " ").title())


def _after_sales_status_label(status: str | None) -> str | None:
    labels = {
        "submitted": "Submitted",
        "under_review": "Under review",
        "awaiting_return": "Awaiting return",
        "partial_offer": "Partial offer pending",
        "approved": "Approved",
        "rejected": "Rejected",
        "completed": "Completed",
        "closed": "Closed",
    }
    if not status:
        return None
    return labels.get(status, status.replace("_", " ").title())


def _after_sales_type_label(request_type: str) -> str:
    labels = {
        "refund": "Refund only",
        "return_refund": "Return and refund",
        "partial_refund": "Partial refund (keep items)",
        "store_credit": "Store credit",
        "exchange": "Exchange",
        "replacement": "Replacement",
        "price_adjustment": "Price adjustment",
    }
    return labels.get(request_type, request_type.replace("_", " ").title())


def _after_sales_reason_label(reason_code: str) -> str:
    labels = {
        "damaged": "Item arrived damaged",
        "defective": "Defective item",
        "wrong_item": "Wrong item received",
        "wrong_size": "Wrong size or fit",
        "not_as_described": "Item not as described",
        "missing_parts": "Missing parts or accessories",
        "quality_issue": "Quality issue after use",
        "received_late": "Delivered past promised window",
        "changed_mind": "Changed my mind",
        "lower_price": "Lower current price on BestDeal",
    }
    return labels.get(reason_code, reason_code.replace("_", " ").title())


def _open_after_sales_request(order: dict, request_types: set[str]) -> bool:
    open_statuses = {"submitted", "under_review", "awaiting_return"}
    return any(
        request_record.get("type") in request_types
        and request_record.get("status") in open_statuses
        for request_record in order.get("after_sales_requests", [])
    )


def _shipped_at_display(order: dict) -> str:
    return order.get("shipped_at_display") or order.get("estimated_delivery_display")


def _return_window_text(order: dict) -> str:
    if order.get("fulfillment_status") == "delivered":
        return f"Return requests are accepted for {order.get('return_window_days', 30)} days after delivery."
    return "Return requests open after the order has been delivered."


def _price_adjustment_window_text(order: dict) -> str:
    return (
        f"Price adjustment requests are accepted within "
        f"{order.get('price_adjustment_window_days', 14)} days of purchase."
    )


def _price_adjustment_candidates(order: dict, product_map: dict[int, dict]) -> list[dict]:
    candidates: list[dict] = []
    seen_product_ids: set[int] = set()
    for item in order.get("items", []):
        product_id = item["product_id"]
        if product_id in seen_product_ids:
            continue
        seen_product_ids.add(product_id)
        product = _find_product(product_map, product_id)
        if product is None:
            continue
        current_spec = _find_spec(product, item.get("spec_label"))
        current_price = current_spec.get("price", item.get("spec_price", item.get("price", 0)))
        ordered_price = item.get("spec_price", item.get("price", 0))
        if current_price < ordered_price:
            candidates.append(
                {
                    "product_id": product_id,
                    "name": item["name"],
                    "spec_label": item.get("spec_label", "Standard"),
                    "ordered_price": ordered_price,
                    "current_price": current_price,
                    "adjustment_amount": round(ordered_price - current_price, 2),
                }
            )
    return candidates


def _refund_request_available(order: dict) -> bool:
    """Refund/return-refund flow available when delivered.

    NOTE: Multi-request unlock — we no longer block on a single open
    refund/return_refund. Different items can have separate refund cases on
    the same order. The form-level item filter prevents picking items already
    referenced by an open refund request.
    """
    return order.get("fulfillment_status") == "delivered"


def _exchange_request_available(order: dict) -> bool:
    """Exchange/replacement flow available when delivered."""
    return order.get("fulfillment_status") == "delivered"


def _items_already_under_open_refund(order: dict) -> set[int]:
    """Return product_ids already referenced by an open (submitted/under_review)
    refund-family request on this order."""
    blocking_types = {"refund", "return_refund", "partial_refund", "store_credit"}
    open_statuses = {"submitted", "under_review", "partial_offer", "approved"}
    blocked: set[int] = set()
    for record in order.get("after_sales_requests", []) or []:
        if record.get("type") in blocking_types and record.get("status") in open_statuses:
            for pid in record.get("item_product_ids") or []:
                blocked.add(int(pid))
    return blocked


def _items_already_under_open_exchange(order: dict) -> set[int]:
    blocking_types = {"exchange", "replacement"}
    open_statuses = {"submitted", "under_review", "partial_offer", "approved"}
    blocked: set[int] = set()
    for record in order.get("after_sales_requests", []) or []:
        if record.get("type") in blocking_types and record.get("status") in open_statuses:
            for pid in record.get("item_product_ids") or []:
                blocked.add(int(pid))
    return blocked


def _price_adjustment_request_available(order: dict, product_map: dict[int, dict]) -> bool:
    return (
        order.get("fulfillment_status") in {"awaiting_shipment", "shipped", "delivered"}
        and not _open_after_sales_request(order, {"price_adjustment"})
        and bool(_price_adjustment_candidates(order, product_map))
    )


def _order_timeline(order: dict) -> list[dict]:
    status = order.get("fulfillment_status", "awaiting_shipment")
    timeline = [
        {
            "title": "Order placed",
            "detail": order.get("placed_at_display"),
            "state": "done",
        },
        {
            "title": "Payment confirmed",
            "detail": order.get("payment_confirmed_display"),
            "state": "done",
        },
    ]
    if status == "canceled":
        timeline.append(
            {
                "title": "Order canceled",
                "detail": order.get("canceled_at_display", "Cancellation completed."),
                "state": "current",
            }
        )
        return timeline
    if status == "awaiting_shipment":
        timeline.append(
            {
                "title": "Awaiting shipment",
                "detail": "The seller is preparing your order.",
                "state": "current",
            }
        )
        timeline.append(
            {
                "title": "Estimated delivery",
                "detail": order.get("estimated_delivery_display"),
                "state": "upcoming",
            }
        )
        return timeline
    if status == "shipped":
        timeline.append(
            {
                "title": "Shipped",
                "detail": _shipped_at_display(order),
                "state": "current",
            }
        )
        timeline.append(
            {
                "title": "Estimated delivery",
                "detail": order.get("estimated_delivery_display"),
                "state": "upcoming",
            }
        )
        return timeline
    timeline.append(
        {
            "title": "Delivered",
            "detail": order.get("delivered_at_display") or order.get("estimated_delivery_display"),
            "state": "done",
        }
    )
    return timeline


def _visible_after_sales_requests(order: dict) -> list[dict]:
    product_names = {item["product_id"]: item["name"] for item in order.get("items", [])}
    visible_requests = []
    for request_record in order.get("after_sales_requests", []):
        visible_requests.append(
            {
                **request_record,
                "type_label": _after_sales_type_label(request_record.get("type", "")),
                "status_label": _after_sales_status_label(request_record.get("status")),
                "reason_label": _after_sales_reason_label(request_record.get("reason_code", "")),
                "item_names": [
                    product_names[product_id]
                    for product_id in request_record.get("item_product_ids", [])
                    if product_id in product_names
                ],
            }
        )
    return visible_requests


def _build_visible_order(order: dict, product_map: dict[int, dict]) -> dict:
    visible_order = deepcopy(order)
    visible_order["fulfillment_status_label"] = _fulfillment_status_label(
        order.get("fulfillment_status"),
    )
    visible_order["timeline"] = _order_timeline(order)
    visible_order["after_sales_requests_visible"] = _visible_after_sales_requests(order)
    visible_order["refund_request_available"] = _refund_request_available(order)
    visible_order["exchange_request_available"] = _exchange_request_available(order)
    visible_order["price_adjustment_candidates"] = _price_adjustment_candidates(order, product_map)
    visible_order["price_adjustment_request_available"] = _price_adjustment_request_available(
        order,
        product_map,
    )
    visible_order["return_window_text"] = _return_window_text(order)
    visible_order["price_adjustment_window_text"] = _price_adjustment_window_text(order)
    for item in visible_order.get("items", []):
        pid = item.get("product_id")
        product = product_map.get(pid) if pid is not None else None
        item["product_name"] = product["name"] if product else f"Product #{pid}"
    latest_request = visible_order["after_sales_requests_visible"][-1] if visible_order["after_sales_requests_visible"] else None
    visible_order["latest_request_summary"] = (
        f"{latest_request['type_label']} — {latest_request['status_label']}"
        if latest_request
        else None
    )
    return visible_order


# -- Pages --


@blueprint.route("/")
def index():
    products, shops, product_map, shop_map = _load_catalog()
    coupons = load_coupons(_data_dir())
    site_home = _load_site_home_config()
    featured_ids = set(site_home.get("search_featured_product_ids", []))
    promo_strip = [
        _resolve_home_marketing_unit(unit, coupons, shop_map)
        for unit in site_home.get("promo_strip", [])
    ]
    hero_config = site_home.get("hero_campaigns", {})
    hero = {
        "main": _resolve_home_marketing_unit(hero_config.get("main", {}), coupons, shop_map),
        "secondary": [
            _resolve_home_marketing_unit(unit, coupons, shop_map)
            for unit in hero_config.get("secondary", [])
        ],
    }

    decorated_products = [
        _decorate_listing_product(product, shop_map, coupons, featured_ids)
        for product in products
    ]
    decorated_product_map = {product["id"]: product for product in decorated_products}

    collection_rails = []
    for rail in site_home.get("collection_rails", []):
        rail_products = _collection_products(
            rail.get("strategy", ""),
            decorated_products,
            shop_map,
            coupons,
            rail.get("limit", 4),
        )
        collection_rails.append(
            {
                **rail,
                "products": rail_products,
            }
        )

    featured_stores = [
        shop_map[shop_id]
        for shop_id in site_home.get("featured_store_ids", [])
        if shop_id in shop_map
    ]
    return render_template(
        "shopping/index.html",
        hero=hero,
        promo_strip=promo_strip,
        department_rail=site_home.get("department_rail", []),
        collection_rails=collection_rails,
        featured_stores=featured_stores,
        product_map=decorated_product_map,
    )


@blueprint.route("/search")
def search():
    filters = _search_filter_state()
    query = filters["q"].lower()
    page = request.args.get("page", "1").strip()
    page = int(page) if page.isdigit() else 1

    products, _, _, shop_map = _load_catalog()
    coupons = load_coupons(_data_dir())
    site_home = _load_site_home_config()
    featured_ids = set(site_home.get("search_featured_product_ids", []))

    filtered_results = [
        product for product in products
        if _matches_search_query(product, query)
        and _matches_search_filters(product, filters, shop_map, coupons)
    ]
    sorted_results = _sort_search_results(filtered_results, query, filters["sort"])
    paged_results, pagination = _paginate_products(sorted_results, page)
    decorated_results = [
        _decorate_listing_product(product, shop_map, coupons, featured_ids)
        for product in paged_results
    ]

    pagination_links = {
        "has_prev": pagination["page"] > 1,
        "has_next": pagination["page"] < pagination["total_pages"],
        "prev_href": _search_url(filters, page=pagination["page"] - 1) if pagination["page"] > 1 else None,
        "next_href": _search_url(filters, page=pagination["page"] + 1) if pagination["page"] < pagination["total_pages"] else None,
        "pages": [
            {
                "number": page_number,
                "href": _search_url(filters, page=page_number),
                "current": page_number == pagination["page"],
            }
            for page_number in range(1, pagination["total_pages"] + 1)
        ],
    }

    return render_template(
        "shopping/search.html",
        query=filters["q"],
        products=decorated_results,
        filters=filters,
        filter_options=_search_filter_options(products),
        active_chips=_active_search_chips(filters),
        clear_all_href=url_for("shopping.search"),
        pagination=pagination,
        pagination_links=pagination_links,
        sort_form_params={key: value for key, value in filters.items() if key != "sort" and value},
    )


@blueprint.route("/product/<int:pid>")
def product_detail(pid: int):
    products, _, product_map, _ = _load_catalog()
    product = _find_product(product_map, pid)
    if product is None:
        return "Product not found", 404

    review_sort = request.args.get("review_sort", "default")
    reviews = [review for review in load_reviews(_data_dir()) if review["product_id"] == pid]
    reviews = _sort_reviews(reviews, review_sort)
    public_reviews = _strip_meta(reviews)
    visible_reviews = public_reviews[:3]
    extra_reviews = public_reviews[3:]
    review_summary = _review_summary(product, public_reviews)
    recommendation_rails = _collect_recommendation_rails(product, products)

    state = get_state()
    wishlist_entry = state.get_wishlist_entry(pid)

    return render_template(
        "shopping/product.html",
        product=product,
        review_sort=review_sort,
        review_summary=review_summary,
        visible_reviews=visible_reviews,
        extra_reviews=extra_reviews,
        recommendation_rails=recommendation_rails,
        wishlist_entry=wishlist_entry,
    )


@blueprint.route("/product/<int:pid>/reviews")
def product_reviews(pid: int):
    products, _, product_map, _ = _load_catalog()
    product = _find_product(product_map, pid)
    if product is None:
        return "Product not found", 404

    review_sort = request.args.get("review_sort", "default")
    reviews = [review for review in load_reviews(_data_dir()) if review["product_id"] == pid]
    reviews = _sort_reviews(reviews, review_sort)
    all_reviews = _strip_meta(reviews)
    review_summary = _review_summary(product, all_reviews)

    return render_template(
        "shopping/product_reviews.html",
        product=product,
        review_sort=review_sort,
        review_summary=review_summary,
        reviews=all_reviews,
    )


@blueprint.route("/shop/<int:sid>")
def shop_page(sid: int):
    products, shops, product_map, shop_map = _load_catalog()
    shop = next((record for record in shops if record["id"] == sid), None)
    if shop is None:
        return "Shop not found", 404

    section_slug = request.args.get("section", "all")
    sort_by = _normalize_shop_sort(request.args.get("sort", "default"))
    visible_sections = _visible_shop_sections(shop)
    active_section, section_products = _resolve_section_from_list(
        visible_sections,
        product_map,
        section_slug,
    )
    listing_products = _sort_shop_products(section_products, sort_by)
    coupons = [
        coupon for coupon in load_coupons(_data_dir())
        if coupon.get("source") == "shop" and coupon.get("shop_id") == sid
    ]
    state = get_state()
    coupon_groups = _group_shop_coupons(coupons, state, product_map, shop_map)

    return render_template(
        "shopping/shop.html",
        shop=shop,
        visible_sections=visible_sections,
        active_section=active_section,
        section_products=listing_products,
        sort_by=sort_by,
        coupon_groups=coupon_groups,
        is_following=state.is_following_shop(sid),
        is_member=state.is_shop_member(sid),
    )


@blueprint.route("/shop/<int:sid>/profile")
def shop_profile_page(sid: int):
    _, shops, _, _ = _load_catalog()
    shop = next((record for record in shops if record["id"] == sid), None)
    if shop is None:
        return "Shop not found", 404

    state = get_state()
    return render_template(
        "shopping/shop_profile.html",
        shop=shop,
        is_following=state.is_following_shop(sid),
        is_member=state.is_shop_member(sid),
    )


@blueprint.route("/shop/<int:sid>/follow", methods=["POST"])
def shop_follow(sid: int):
    state = get_state()
    if state.is_following_shop(sid):
        state.unfollow_shop(sid)
        flash("Store unfollowed.", "info")
    else:
        state.follow_shop(sid)
        flash("Store followed. Any follower-only offers are now available to claim.", "success")
    referer = request.form.get("referer", url_for("shopping.shop_page", sid=sid))
    return redirect(referer)


@blueprint.route("/shop/<int:sid>/membership", methods=["POST"])
def shop_membership(sid: int):
    state = get_state()
    if state.is_shop_member(sid):
        state.leave_shop_membership(sid)
        flash("Store membership removed.", "info")
    else:
        state.join_shop_membership(sid)
        flash("Store membership joined. Member offers are now available to claim.", "success")
    referer = request.form.get("referer", url_for("shopping.shop_page", sid=sid))
    return redirect(referer)


@blueprint.route("/wishlist")
def wishlist_page():
    _, _, product_map, _ = _load_catalog()
    wishlist_items = []
    for entry in get_state().wishlist:
        product = _find_product(product_map, entry["product_id"])
        if product is None:
            continue
        wishlist_items.append(
            {
                **entry,
                "product": product,
            }
        )

    return render_template("shopping/wishlist.html", wishlist=wishlist_items)


# -- Coupons --


@blueprint.route("/deals")
def deals_page():
    coupons = load_coupons(_data_dir())
    _, shops, product_map, shop_map = _load_catalog()
    site_home = _load_site_home_config()
    state = get_state()
    decorated = [
        {
            **_coupon_state(coupon, state),
            "coupon": _decorate_coupon(coupon, product_map, shop_map),
        }
        for coupon in coupons
    ]
    featured_units = [
        _resolve_home_marketing_unit(unit, coupons, shop_map)
        for unit in [
            site_home.get("hero_campaigns", {}).get("main", {}),
            *site_home.get("hero_campaigns", {}).get("secondary", []),
        ]
        if unit
    ]
    return render_template(
        "shopping/deals.html",
        featured_units=featured_units,
        site_deals=[
            entry for entry in decorated
            if entry["coupon"].get("source") == "site"
        ],
        member_offers=[
            entry for entry in decorated
            if entry["coupon"].get("source") == "shop"
            and entry["coupon"].get("claim_method") == "member"
        ],
        store_offers=[
            entry for entry in decorated
            if entry["coupon"].get("source") == "shop"
            and entry["coupon"].get("claim_method") != "member"
        ],
        saved_offers=[entry for entry in decorated if entry["state"] == "claimed"],
    )


@blueprint.route("/coupons")
def coupon_center():
    return redirect(url_for("shopping.deals_page"))


@blueprint.route("/coupons/claim", methods=["POST"])
def coupon_claim():
    coupon_id = request.form["coupon_id"]
    coupons = load_coupons(_data_dir())
    coupon = next((record for record in coupons if record["id"] == coupon_id), None)
    state = get_state()
    if coupon is not None and _can_claim_coupon(coupon, state):
        state.claim_coupon(coupon_id)
        flash("Offer saved to your account.", "success")
    elif coupon is not None:
        flash("This offer is still locked. Meet the store requirement first.", "warning")
    referer = request.form.get("referer", url_for("shopping.deals_page"))
    return redirect(referer)


# -- Cart --


@blueprint.route("/cart")
def cart():
    return render_template("shopping/cart.html", cart=get_state().cart)


@blueprint.route("/cart/add", methods=["POST"])
def cart_add():
    product_id = int(request.form["product_id"])
    spec_label = request.form.get("spec_label", "Standard")
    quantity = request.form.get("quantity", 1)

    _, _, product_map, _ = _load_catalog()
    product = _find_product(product_map, product_id)
    if product is None:
        return "Product not found", 404

    get_state().add_to_cart(_build_order_item(product, spec_label, quantity))
    flash(f"Added {product['name']} to your cart.", "success")
    return redirect(url_for("shopping.cart"))


@blueprint.route("/cart/remove", methods=["POST"])
def cart_remove():
    product_id = int(request.form["product_id"])
    spec_label = request.form.get("spec_label")
    get_state().remove_from_cart(product_id, spec_label)
    flash("Removed the item from your cart.", "info")
    return redirect(url_for("shopping.cart"))


@blueprint.route("/cart/select", methods=["POST"])
def cart_select():
    product_id = int(request.form["product_id"])
    spec_label = request.form.get("spec_label")
    selected = "selected" in request.form
    get_state().set_cart_selection(product_id, selected, spec_label)
    flash("Updated which cart items are selected for checkout.", "info")
    return redirect(url_for("shopping.cart"))


@blueprint.route("/cart/update", methods=["POST"])
def cart_update():
    product_id = int(request.form["product_id"])
    spec_label = request.form.get("spec_label")
    try:
        quantity = int(request.form.get("quantity", 1))
    except (TypeError, ValueError):
        quantity = 1
    get_state().set_cart_quantity(product_id, quantity, spec_label)
    flash("Updated cart quantity.", "success")
    return redirect(url_for("shopping.cart"))


# -- Wishlist and instant purchase --


@blueprint.route("/wishlist/add", methods=["POST"])
def wishlist_add():
    product_id = int(request.form["product_id"])
    spec_label = request.form.get("spec_label", "Standard")
    referer = request.form.get("referer", url_for("shopping.product_detail", pid=product_id))

    _, _, product_map, _ = _load_catalog()
    product = _find_product(product_map, product_id)
    if product is None:
        return "Product not found", 404

    get_state().add_to_wishlist(
        build_wishlist_entry(
            product,
            shop_name=product["shop_name"],
            preferred_spec_label=spec_label,
            selected=False,
        )
    )
    flash(f"Saved {product['name']} to your wishlist.", "success")
    return redirect(referer)


@blueprint.route("/wishlist/remove", methods=["POST"])
def wishlist_remove():
    product_id = int(request.form["product_id"])
    referer = request.form.get("referer", url_for("shopping.wishlist_page"))
    get_state().remove_from_wishlist(product_id)
    flash("Removed the item from your wishlist.", "info")
    return redirect(referer)


@blueprint.route("/wishlist/select", methods=["POST"])
def wishlist_select():
    product_id = int(request.form["product_id"])
    selected = "selected" in request.form
    get_state().set_wishlist_selection(product_id, selected)
    flash("Updated wishlist selection.", "info")
    return redirect(url_for("shopping.wishlist_page"))


@blueprint.route("/wishlist/move-selected", methods=["POST"])
def wishlist_move_selected():
    _, _, product_map, shop_map = _load_catalog()
    moved_count = get_state().move_selected_wishlist_to_cart(product_map, shop_map)
    if moved_count:
        flash(
            f"Moved {moved_count} selected {_item_label(moved_count)} from your wishlist to cart.",
            "success",
        )
    else:
        flash("Select at least one wishlist item to move.", "warning")
    return redirect(url_for("shopping.wishlist_page"))


@blueprint.route("/wishlist/remove-selected", methods=["POST"])
def wishlist_remove_selected():
    removed_count = get_state().remove_selected_wishlist()
    if removed_count:
        flash(
            f"Removed {removed_count} selected {_item_label(removed_count)} from your wishlist.",
            "info",
        )
    else:
        flash("Select at least one wishlist item to remove.", "warning")
    return redirect(url_for("shopping.wishlist_page"))


@blueprint.route("/buy-now", methods=["POST"])
def buy_now():
    product_id = int(request.form["product_id"])
    spec_label = request.form.get("spec_label", "Standard")
    quantity = request.form.get("quantity", 1)

    _, _, product_map, _ = _load_catalog()
    product = _find_product(product_map, product_id)
    if product is None:
        return "Product not found", 404

    get_state().set_buy_now_item(_build_order_item(product, spec_label, quantity))
    flash("Opened instant checkout for the selected item.", "success")
    return redirect(url_for("shopping.checkout", mode="buy_now"))


# -- Checkout --


@blueprint.route("/checkout", methods=["GET", "POST"])
def checkout():
    state = get_state()
    _, shops, product_map, shop_map = _load_catalog()
    all_coupons = load_coupons(_data_dir())
    mode = _checkout_mode()

    if request.method == "GET":
        items = state.checkout_items(mode)
        if not items:
            return redirect(url_for("shopping.cart"))

        preview = compute_price_breakdown(items, shop_map, [])
        available_coupons = [
            _decorate_coupon(coupon, product_map, shop_map)
            for coupon in all_coupons
            if coupon["id"] in state.claimed_coupons
        ]

        return render_template(
            "shopping/checkout.html",
            items=items,
            preview=preview,
            coupons=available_coupons,
            order=None,
            mode=mode,
        )

    coupon_ids = request.form.getlist("coupon_ids")
    order = state.checkout(shops, coupon_ids, all_coupons, mode=mode)
    if not order:
        return redirect(url_for("shopping.cart"))

    return render_template("shopping/order_confirm.html", order=order, mode=mode)


# -- Order History --


@blueprint.route("/orders")
def orders():
    _, _, product_map, _ = _load_catalog()
    visible_orders = []
    for order in get_state().order_history:
        visible_orders.append(_build_visible_order(order, product_map))
    return render_template(
        "shopping/orders.html",
        orders=visible_orders,
    )


@blueprint.route("/orders/<int:oid>")
def order_detail(oid: int):
    _, _, product_map, _ = _load_catalog()
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404
    return render_template(
        "shopping/order_detail.html",
        order=_build_visible_order(order, product_map),
    )


@blueprint.route("/orders/<int:oid>/cancel", methods=["POST"])
def order_cancel(oid: int):
    order = get_state().cancel_order(oid)
    if order is None:
        flash("This order can no longer be canceled.", "warning")
    else:
        flash(f"Order #{oid} has been canceled.", "success")
    return redirect(url_for("shopping.order_detail", oid=oid))


@blueprint.route("/orders/<int:oid>/buy-again", methods=["POST"])
def order_buy_again(oid: int):
    added_count = get_state().reorder_order(oid)
    if added_count:
        flash(
            f"Added {added_count} {_item_label(added_count)} from order #{oid} back to your cart.",
            "success",
        )
        return redirect(url_for("shopping.cart"))
    flash("We couldn't add items from that order back to your cart.", "warning")
    return redirect(url_for("shopping.orders"))


@blueprint.route("/orders/<int:oid>/after-sales")
def order_after_sales(oid: int):
    _, _, product_map, _ = _load_catalog()
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404
    return render_template(
        "shopping/order_after_sales.html",
        order=_build_visible_order(order, product_map),
    )


@blueprint.route("/orders/<int:oid>/after-sales/refund", methods=["GET", "POST"])
def order_after_sales_refund(oid: int):
    refund_reason_options = [
        ("damaged", "Item arrived damaged"),
        ("defective", "Defective item"),
        ("wrong_item", "Wrong item received"),
        ("not_as_described", "Item not as described"),
        ("missing_parts", "Missing parts or accessories"),
        ("quality_issue", "Quality issue after use"),
        ("received_late", "Delivered past promised window"),
        ("changed_mind", "Changed my mind"),
    ]
    _, _, product_map, _ = _load_catalog()
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404

    visible_order = _build_visible_order(order, product_map)
    blocked_product_ids = _items_already_under_open_refund(order)
    eligible_items = [
        {
            "product_id": item["product_id"],
            "name": item["name"],
            "spec_label": item.get("spec_label", "Standard"),
            "quantity": item.get("quantity", 1),
        }
        for item in order.get("items", [])
        if item["product_id"] not in blocked_product_ids
    ]

    error_message = None
    if request.method == "POST":
        request_type = request.form.get("request_type", "return_refund")
        selected_product_ids = sorted(
            {
                int(product_id)
                for product_id in request.form.getlist("product_ids")
                if product_id.isdigit()
            }
        )
        reason_code = request.form.get("reason_code", "")
        reason_note = request.form.get("reason_note", "").strip()

        valid_product_ids = {item["product_id"] for item in order.get("items", [])}
        selected_product_ids = [
            product_id for product_id in selected_product_ids
            if product_id in valid_product_ids and product_id not in blocked_product_ids
        ]

        if not visible_order["refund_request_available"]:
            error_message = "Return or refund requests become available after delivery."
        elif request_type not in {"refund", "return_refund", "partial_refund", "store_credit"}:
            error_message = "Choose a valid request type."
        elif reason_code not in {option[0] for option in refund_reason_options}:
            error_message = "Choose a reason for the request."
        elif not selected_product_ids:
            error_message = "Select at least one item for the request."
        else:
            if reason_code == "changed_mind" and request_type == "refund":
                request_type = "return_refund"
            get_state().submit_after_sales_request(
                oid,
                request_type=request_type,
                reason_code=reason_code,
                reason_note=reason_note,
                item_product_ids=selected_product_ids,
                status="submitted",
                resolution_summary="Review in progress. We will confirm the next step after verification.",
            )
            flash("After-sales request submitted.", "success")
            return redirect(url_for("shopping.order_detail", oid=oid))

    return render_template(
        "shopping/after_sales_form.html",
        order=visible_order,
        form_title="Request return or refund",
        request_kind="refund",
        error_message=error_message,
        eligible_items=eligible_items,
        reason_options=refund_reason_options,
        request_type_options=[
            ("refund", "Refund only"),
            ("return_refund", "Return and refund"),
            ("partial_refund", "Partial refund (keep items)"),
            ("store_credit", "Store credit"),
        ],
        submit_label="Submit request",
    )


@blueprint.route("/orders/<int:oid>/after-sales/exchange", methods=["GET", "POST"])
def order_after_sales_exchange(oid: int):
    exchange_reason_options = [
        ("wrong_item", "Wrong item received"),
        ("wrong_size", "Wrong size or fit"),
        ("damaged", "Item arrived damaged"),
        ("defective", "Defective item"),
        ("not_as_described", "Item not as described"),
    ]
    _, _, product_map, _ = _load_catalog()
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404

    visible_order = _build_visible_order(order, product_map)
    blocked_product_ids = _items_already_under_open_exchange(order)
    eligible_items = [
        {
            "product_id": item["product_id"],
            "name": item["name"],
            "spec_label": item.get("spec_label", "Standard"),
            "quantity": item.get("quantity", 1),
        }
        for item in order.get("items", [])
        if item["product_id"] not in blocked_product_ids
    ]

    error_message = None
    if request.method == "POST":
        request_type = request.form.get("request_type", "exchange")
        selected_product_ids = sorted(
            {
                int(product_id)
                for product_id in request.form.getlist("product_ids")
                if product_id.isdigit()
            }
        )
        reason_code = request.form.get("reason_code", "")
        reason_note = request.form.get("reason_note", "").strip()

        valid_product_ids = {item["product_id"] for item in order.get("items", [])}
        selected_product_ids = [
            product_id for product_id in selected_product_ids
            if product_id in valid_product_ids and product_id not in blocked_product_ids
        ]

        if not visible_order["exchange_request_available"]:
            error_message = "Exchange requests become available after delivery."
        elif request_type not in {"exchange", "replacement"}:
            error_message = "Choose a valid request type."
        elif reason_code not in {option[0] for option in exchange_reason_options}:
            error_message = "Choose a reason for the request."
        elif not selected_product_ids:
            error_message = "Select at least one item for the request."
        else:
            get_state().submit_after_sales_request(
                oid,
                request_type=request_type,
                reason_code=reason_code,
                reason_note=reason_note,
                item_product_ids=selected_product_ids,
                status="submitted",
                resolution_summary=(
                    "Exchange request received. We will arrange a replacement or "
                    "matching variant after inspection."
                ),
            )
            flash("Exchange request submitted.", "success")
            return redirect(url_for("shopping.order_detail", oid=oid))

    return render_template(
        "shopping/after_sales_form.html",
        order=visible_order,
        form_title="Request exchange or replacement",
        request_kind="exchange",
        error_message=error_message,
        eligible_items=eligible_items,
        reason_options=exchange_reason_options,
        request_type_options=[
            ("exchange", "Exchange (same listing, correct variant)"),
            ("replacement", "Replacement (warranty replacement)"),
        ],
        submit_label="Submit request",
    )


@blueprint.route("/orders/<int:oid>/after-sales/<int:rid>/confirm-receipt", methods=["POST"])
def order_after_sales_confirm_receipt(oid: int, rid: int):
    """Agent transitions an approved request to 'completed' to confirm
    that the return/exchange shipment was received."""
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404
    target = next(
        (rec for rec in order.get("after_sales_requests") or []
         if int(rec.get("request_id", -1)) == int(rid)),
        None,
    )
    if target is None:
        return "Request not found", 404
    if target.get("status") != "approved":
        flash("Receipt can only be confirmed after the store approves the case.", "warning")
        return redirect(url_for("shopping.order_detail", oid=oid))
    get_state().update_after_sales_request_status(
        oid, rid,
        new_status="completed",
        resolution_summary="Customer confirmed receipt. Case closed.",
    )
    flash("Receipt confirmed. Case marked as completed.", "success")
    return redirect(url_for("shopping.order_detail", oid=oid))


@blueprint.route("/orders/<int:oid>/after-sales/<int:rid>/accept-offer", methods=["POST"])
def order_after_sales_accept_offer(oid: int, rid: int):
    """Agent accepts a partial-refund counter-offer from the store."""
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404
    target = next(
        (rec for rec in order.get("after_sales_requests") or []
         if int(rec.get("request_id", -1)) == int(rid)),
        None,
    )
    if target is None:
        return "Request not found", 404
    if target.get("status") != "partial_offer":
        flash("No partial offer is awaiting your decision.", "warning")
        return redirect(url_for("shopping.order_detail", oid=oid))
    get_state().update_after_sales_request_status(
        oid, rid,
        new_status="approved",
        resolution_summary="Customer accepted the partial offer. Awaiting completion.",
    )
    flash("Partial offer accepted.", "success")
    return redirect(url_for("shopping.order_detail", oid=oid))


@blueprint.route("/orders/<int:oid>/after-sales/<int:rid>/decline-offer", methods=["POST"])
def order_after_sales_decline_offer(oid: int, rid: int):
    """Agent declines a partial-refund counter-offer; case is rejected."""
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404
    target = next(
        (rec for rec in order.get("after_sales_requests") or []
         if int(rec.get("request_id", -1)) == int(rid)),
        None,
    )
    if target is None:
        return "Request not found", 404
    if target.get("status") != "partial_offer":
        flash("No partial offer is awaiting your decision.", "warning")
        return redirect(url_for("shopping.order_detail", oid=oid))
    get_state().update_after_sales_request_status(
        oid, rid,
        new_status="rejected",
        resolution_summary="Customer declined the partial offer. Case closed without resolution.",
    )
    flash("Partial offer declined.", "info")
    return redirect(url_for("shopping.order_detail", oid=oid))


@blueprint.route("/orders/<int:oid>/after-sales/price-adjustment", methods=["GET", "POST"])
def order_after_sales_price_adjustment(oid: int):
    _, _, product_map, _ = _load_catalog()
    order = get_state().get_order(oid)
    if order is None:
        return "Order not found", 404

    visible_order = _build_visible_order(order, product_map)
    candidates = visible_order["price_adjustment_candidates"]
    candidate_ids = {candidate["product_id"] for candidate in candidates}
    error_message = None

    if request.method == "POST":
        selected_product_ids = sorted(
            {
                int(product_id)
                for product_id in request.form.getlist("product_ids")
                if product_id.isdigit()
            }
        )
        reason_code = request.form.get("reason_code", "")
        reason_note = request.form.get("reason_note", "").strip()
        selected_product_ids = [
            product_id for product_id in selected_product_ids if product_id in candidate_ids
        ]
        if not visible_order["price_adjustment_request_available"]:
            error_message = "No eligible price adjustment is available for this order right now."
        elif reason_code != "lower_price":
            error_message = "Choose a reason for the request."
        elif not selected_product_ids:
            error_message = "Select at least one eligible item."
        else:
            potential_amount = round(
                sum(
                    candidate["adjustment_amount"]
                    for candidate in candidates
                    if candidate["product_id"] in selected_product_ids
                ),
                2,
            )
            get_state().submit_after_sales_request(
                oid,
                request_type="price_adjustment",
                reason_code=reason_code,
                reason_note=reason_note,
                item_product_ids=selected_product_ids,
                status="submitted",
                resolution_summary=(
                    f"Review in progress. Potential adjustment under review: "
                    f"{_format_currency(potential_amount)}."
                ),
            )
            flash("Price adjustment request submitted.", "success")
            return redirect(url_for("shopping.order_detail", oid=oid))

    return render_template(
        "shopping/after_sales_form.html",
        order=visible_order,
        form_title="Request price adjustment",
        request_kind="price_adjustment",
        error_message=error_message,
        eligible_items=candidates,
        reason_options=[("lower_price", "Lower current price on BestDeal")],
        request_type_options=[],
        submit_label="Submit request",
    )


@blueprint.route("/orders/<int:oid>/refund", methods=["POST"])
def order_refund(oid: int):
    return redirect(url_for("shopping.order_after_sales_refund", oid=oid))


@blueprint.route("/orders/<int:oid>/price_protect", methods=["POST"])
def order_price_protect(oid: int):
    return redirect(url_for("shopping.order_after_sales_price_adjustment", oid=oid))
