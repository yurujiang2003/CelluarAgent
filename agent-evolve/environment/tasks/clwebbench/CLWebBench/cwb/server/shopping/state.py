"""Server-side state for the shopping site (single-user, module-level singleton)."""

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta


ORDER_TIME_BASE = datetime(2026, 4, 1, 9, 30)


def _format_datetime(value: datetime) -> str:
    return value.strftime("%b %d, %Y %I:%M %p")


def _default_order_times(order_id: int, items: list[dict]) -> tuple[datetime, datetime]:
    placed_at = ORDER_TIME_BASE + timedelta(
        days=order_id - 1,
        hours=((order_id - 1) % 4) * 2,
    )
    estimated_delivery = placed_at + timedelta(
        days=max((item.get("shipping_days") or 3) for item in items) if items else 3,
    )
    return placed_at, estimated_delivery


def _normalize_after_sales_request(
    request_record: dict,
    placed_at: datetime,
    request_index: int,
) -> dict:
    normalized = deepcopy(request_record)
    normalized["request_id"] = int(normalized.get("request_id", request_index))
    normalized["type"] = normalized.get("type", "refund")
    normalized["reason_code"] = normalized.get("reason_code", "")
    normalized["reason_note"] = normalized.get("reason_note", "").strip()
    normalized["item_product_ids"] = list(normalized.get("item_product_ids", []))
    normalized["status"] = normalized.get("status", "submitted")
    normalized["status_label"] = normalized.get(
        "status_label",
        normalized["status"].replace("_", " ").title(),
    )
    submitted_at = normalized.get("submitted_at_iso")
    if submitted_at:
        submitted_at_dt = datetime.fromisoformat(submitted_at)
    else:
        submitted_at_dt = placed_at + timedelta(hours=2 + request_index)
        normalized["submitted_at_iso"] = submitted_at_dt.isoformat()
    normalized["submitted_at_display"] = normalized.get(
        "submitted_at_display",
        _format_datetime(submitted_at_dt),
    )
    normalized["resolution_summary"] = normalized.get(
        "resolution_summary",
        "Review in progress. We will notify you after verification.",
    )
    return normalized


def _normalize_seed_order(
    order: dict,
    fallback_order_id: int,
    product_map: dict[int, dict] | None = None,
    shop_map: dict[int, dict] | None = None,
    coupon_map: dict[str, dict] | None = None,
) -> dict:
    normalized = deepcopy(order)
    raw_items = list(normalized.get("items", []))
    if product_map is not None and shop_map is not None:
        items = [
            _normalize_seed_item(item, product_map, shop_map)
            for item in raw_items
        ]
    else:
        items = list(raw_items)
    order_id = int(normalized.get("order_id", fallback_order_id))
    normalized["order_id"] = order_id
    normalized["items"] = items
    normalized["checkout_mode"] = normalized.get("checkout_mode", "cart")
    normalized["applied_coupons"] = list(normalized.get("applied_coupons", []))
    normalized["fulfillment_status"] = normalized.get("fulfillment_status", "awaiting_shipment")
    normalized["return_window_days"] = int(normalized.get("return_window_days", 30))
    normalized["price_adjustment_window_days"] = int(
        normalized.get("price_adjustment_window_days", 14),
    )

    placed_at_iso = normalized.get("placed_at_iso")
    if placed_at_iso:
        placed_at = datetime.fromisoformat(placed_at_iso)
    else:
        placed_at, estimated_delivery = _default_order_times(order_id, items)
        normalized["placed_at_iso"] = placed_at.isoformat()
        normalized["estimated_delivery_display"] = normalized.get(
            "estimated_delivery_display",
            _format_datetime(estimated_delivery),
        )
    if "estimated_delivery_display" not in normalized:
        _, estimated_delivery = _default_order_times(order_id, items)
        normalized["estimated_delivery_display"] = _format_datetime(estimated_delivery)

    normalized["placed_at_display"] = normalized.get(
        "placed_at_display",
        _format_datetime(placed_at),
    )
    normalized["payment_confirmed_display"] = normalized.get(
        "payment_confirmed_display",
        _format_datetime(placed_at + timedelta(minutes=2)),
    )

    if normalized["fulfillment_status"] == "delivered":
        normalized["delivered_at_display"] = normalized.get(
            "delivered_at_display",
            normalized["estimated_delivery_display"],
        )
    else:
        normalized["delivered_at_display"] = normalized.get("delivered_at_display")

    if ("breakdown" not in normalized or "final_price" not in normalized) and shop_map is not None:
        coupon_map = coupon_map or {}
        applied_coupons = [
            coupon_map[coupon_id]
            for coupon_id in normalized["applied_coupons"]
            if coupon_id in coupon_map
        ]
        breakdown = compute_price_breakdown(items, shop_map, applied_coupons)
        normalized["breakdown"] = breakdown
        normalized["final_price"] = breakdown["final_price"]
    else:
        normalized.setdefault("breakdown", {})
        normalized["final_price"] = normalized.get(
            "final_price",
            normalized["breakdown"].get("final_price", 0),
        )

    normalized["after_sales_requests"] = [
        _normalize_after_sales_request(request_record, placed_at, request_index)
        for request_index, request_record in enumerate(
            normalized.get("after_sales_requests", []),
            start=1,
        )
    ]
    return normalized


def _find_spec(product: dict, spec_label: str | None = None) -> dict:
    specs = list(product.get("specs", []))
    if not specs:
        return {}
    if spec_label:
        matched = next((spec for spec in specs if spec.get("label") == spec_label), None)
        if matched is not None:
            return matched
    return specs[0]


def _delivery_methods(product: dict) -> list[str]:
    return sorted(
        {
            option.get("method")
            for option in product.get("shipping_options", [])
            if option.get("method")
        }
    )


def build_state_item(
    product: dict,
    shop_name: str,
    spec_label: str | None = None,
    quantity: int = 1,
    *,
    selected: bool = True,
) -> dict:
    spec = _find_spec(product, spec_label)
    resolved_spec_label = spec.get("label", spec_label or "Standard")
    spec_price = spec.get("price", product.get("base_price", 0))
    return {
        "product_id": product["id"],
        "name": product["name"],
        "category": product["category"],
        "spec_label": resolved_spec_label,
        "spec_price": spec_price,
        "price": spec_price,
        "shop_id": product["shop_id"],
        "shop_name": shop_name,
        "condition": product.get("condition", "new"),
        "shipping_days": product.get("shipping_days"),
        "feature_tags": list(product.get("feature_tags", [])),
        "delivery_methods": _delivery_methods(product),
        "comparison_attributes": deepcopy(product.get("comparison_attributes", {})),
        "compatibility_tags": list(product.get("compatibility_tags", [])),
        "quantity": max(int(quantity), 1),
        "selected": selected,
    }


def build_wishlist_entry(
    product: dict,
    shop_name: str,
    preferred_spec_label: str | None = None,
    *,
    selected: bool = False,
) -> dict:
    spec = _find_spec(product, preferred_spec_label)
    return {
        "product_id": product["id"],
        "product_name": product["name"],
        "shop_id": product["shop_id"],
        "shop_name": shop_name,
        "preferred_spec_label": spec.get("label", preferred_spec_label or "Standard"),
        "selected": selected,
    }


def _normalize_seed_item(
    item_spec: dict,
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
) -> dict:
    product_id = int(item_spec["product_id"])
    product = product_map[product_id]
    shop = shop_map[product["shop_id"]]
    base = build_state_item(
        product,
        shop_name=shop.get("name", ""),
        spec_label=item_spec.get("spec_label"),
        quantity=item_spec.get("quantity", 1),
        selected=item_spec.get("selected", True),
    )
    overrides = {
        key: value
        for key, value in item_spec.items()
        if key not in {"product_id", "spec_label", "quantity", "selected"}
    }
    base.update(overrides)
    return base


def _normalize_wishlist_entry(
    entry_spec: dict,
    product_map: dict[int, dict],
    shop_map: dict[int, dict],
) -> dict:
    product_id = int(entry_spec["product_id"])
    product = product_map[product_id]
    shop = shop_map[product["shop_id"]]
    base = build_wishlist_entry(
        product,
        shop_name=shop.get("name", ""),
        preferred_spec_label=entry_spec.get("preferred_spec_label") or entry_spec.get("spec_label"),
        selected=bool(entry_spec.get("selected", False)),
    )
    overrides = {
        key: value
        for key, value in entry_spec.items()
        if key not in {"product_id", "preferred_spec_label", "spec_label", "selected"}
    }
    base.update(overrides)
    return base


@dataclass
class ShoppingState:
    """Mutable state tracking the agent's actions on the shopping site."""

    cart: list[dict] = field(default_factory=list)
    wishlist: list[dict] = field(default_factory=list)
    buy_now_items: list[dict] = field(default_factory=list)
    followed_shops: list[int] = field(default_factory=list)
    member_shops: list[int] = field(default_factory=list)
    claimed_coupons: list[str] = field(default_factory=list)
    order_history: list[dict] = field(default_factory=list)
    last_order: dict | None = None

    # -- Cart operations --

    @staticmethod
    def _matches_cart_item(
        item: dict,
        product_id: int,
        spec_label: str | None = None,
    ) -> bool:
        return (
            item["product_id"] == product_id
            and (spec_label is None or item.get("spec_label") == spec_label)
        )

    def add_to_cart(self, item: dict) -> None:
        for existing in self.cart:
            if self._matches_cart_item(
                existing,
                item["product_id"],
                item.get("spec_label"),
            ):
                existing["quantity"] += item.get("quantity", 1)
                return
        item.setdefault("quantity", 1)
        item.setdefault("selected", True)
        self.cart.append(item)

    def remove_from_cart(
        self,
        product_id: int,
        spec_label: str | None = None,
    ) -> None:
        self.cart = [
            c for c in self.cart
            if not self._matches_cart_item(c, product_id, spec_label)
        ]

    def set_cart_selection(
        self,
        product_id: int,
        selected: bool,
        spec_label: str | None = None,
    ) -> None:
        for item in self.cart:
            if self._matches_cart_item(item, product_id, spec_label):
                item["selected"] = selected

    def set_cart_quantity(
        self,
        product_id: int,
        quantity: int,
        spec_label: str | None = None,
    ) -> None:
        quantity = max(quantity, 1)
        for item in self.cart:
            if self._matches_cart_item(item, product_id, spec_label):
                item["quantity"] = quantity
                break

    def selected_items(self) -> list[dict]:
        return [c for c in self.cart if c.get("selected", True)]

    def checkout_items(self, mode: str = "cart") -> list[dict]:
        if mode == "buy_now":
            return list(self.buy_now_items)
        return self.selected_items()

    # -- Wishlist operations --

    def add_to_wishlist(self, entry: dict) -> None:
        for existing in self.wishlist:
            if existing["product_id"] == entry["product_id"]:
                existing.update(entry)
                return
        self.wishlist.append(entry)

    def remove_from_wishlist(self, product_id: int) -> None:
        self.wishlist = [
            item for item in self.wishlist if item["product_id"] != product_id
        ]

    def get_wishlist_entry(self, product_id: int) -> dict | None:
        return next(
            (item for item in self.wishlist if item["product_id"] == product_id),
            None,
        )

    def set_wishlist_selection(self, product_id: int, selected: bool) -> None:
        for item in self.wishlist:
            if item.get("product_id") == product_id:
                item["selected"] = selected

    def selected_wishlist_items(self) -> list[dict]:
        return [item for item in self.wishlist if item.get("selected", False)]

    def remove_selected_wishlist(self) -> int:
        selected_ids = {item["product_id"] for item in self.selected_wishlist_items()}
        self.wishlist = [
            item for item in self.wishlist
            if item.get("product_id") not in selected_ids
        ]
        return len(selected_ids)

    def move_selected_wishlist_to_cart(
        self,
        product_map: dict[int, dict],
        shop_map: dict[int, dict],
    ) -> int:
        selected_items = list(self.selected_wishlist_items())
        for entry in selected_items:
            product = product_map.get(entry["product_id"])
            if product is None:
                continue
            shop = shop_map.get(product["shop_id"], {})
            self.add_to_cart(
                build_state_item(
                    product,
                    shop_name=shop.get("name", ""),
                    spec_label=entry.get("preferred_spec_label"),
                    quantity=1,
                    selected=True,
                )
            )
        moved_count = len(selected_items)
        if moved_count:
            selected_ids = {item["product_id"] for item in selected_items}
            self.wishlist = [
                item for item in self.wishlist
                if item.get("product_id") not in selected_ids
            ]
        return moved_count

    # -- Buy now operations --

    def set_buy_now_item(self, item: dict) -> None:
        self.buy_now_items = [item]

    def clear_buy_now(self) -> None:
        self.buy_now_items = []

    # -- Shop engagement operations --

    def follow_shop(self, shop_id: int) -> None:
        if shop_id not in self.followed_shops:
            self.followed_shops.append(shop_id)

    def unfollow_shop(self, shop_id: int) -> None:
        self.followed_shops = [sid for sid in self.followed_shops if sid != shop_id]

    def is_following_shop(self, shop_id: int) -> bool:
        return shop_id in self.followed_shops

    def join_shop_membership(self, shop_id: int) -> None:
        if shop_id not in self.member_shops:
            self.member_shops.append(shop_id)

    def leave_shop_membership(self, shop_id: int) -> None:
        self.member_shops = [sid for sid in self.member_shops if sid != shop_id]

    def is_shop_member(self, shop_id: int) -> bool:
        return shop_id in self.member_shops

    # -- Coupon operations --

    def claim_coupon(self, coupon_id: str) -> None:
        if coupon_id not in self.claimed_coupons:
            self.claimed_coupons.append(coupon_id)

    # -- Orders and after-sales --

    def get_order(self, order_id: int) -> dict | None:
        return next(
            (order for order in self.order_history if order.get("order_id") == order_id),
            None,
        )

    def reorder_order(self, order_id: int) -> int:
        order = self.get_order(order_id)
        if order is None:
            return 0

        added = 0
        for item in order.get("items", []):
            cloned = deepcopy(item)
            cloned["selected"] = True
            self.add_to_cart(cloned)
            added += 1
        return added

    def cancel_order(self, order_id: int) -> dict | None:
        order = self.get_order(order_id)
        if order is None:
            return None
        if order.get("fulfillment_status") not in {"placed", "awaiting_shipment"}:
            return None
        order["fulfillment_status"] = "canceled"
        order["canceled_at_display"] = _format_datetime(
            datetime.fromisoformat(order["placed_at_iso"]) + timedelta(hours=3),
        )
        return order

    def submit_after_sales_request(
        self,
        order_id: int,
        request_type: str,
        reason_code: str,
        reason_note: str,
        item_product_ids: list[int],
        status: str = "submitted",
        resolution_summary: str | None = None,
    ) -> dict | None:
        order = self.get_order(order_id)
        if order is None:
            return None

        requests = order.setdefault("after_sales_requests", [])
        request_id = len(requests) + 1
        submitted_at = datetime.fromisoformat(order["placed_at_iso"]) + timedelta(
            hours=2 + request_id,
        )
        request_record = {
            "request_id": request_id,
            "type": request_type,
            "reason_code": reason_code,
            "reason_note": reason_note.strip(),
            "item_product_ids": list(item_product_ids),
            "status": status,
            "status_label": status.replace("_", " ").title(),
            "submitted_at_display": _format_datetime(submitted_at),
            "resolution_summary": resolution_summary or "Review in progress. We will notify you after verification.",
        }
        requests.append(request_record)
        return request_record

    def update_after_sales_request_status(
        self,
        order_id: int,
        request_id: int,
        new_status: str,
        resolution_summary: str | None = None,
    ) -> dict | None:
        """Move an existing after-sales request to a new status.

        Used by /confirm-receipt, /accept-offer, /decline-offer endpoints.
        Returns the updated record or None if request_id not found.
        """
        order = self.get_order(order_id)
        if order is None:
            return None
        requests = order.get("after_sales_requests") or []
        for record in requests:
            if int(record.get("request_id", -1)) == int(request_id):
                record["status"] = new_status
                record["status_label"] = new_status.replace("_", " ").title()
                if resolution_summary is not None:
                    record["resolution_summary"] = resolution_summary
                return record
        return None

    def seed_orders(
        self,
        orders: list[dict],
        product_map: dict[int, dict] | None = None,
        shop_map: dict[int, dict] | None = None,
        coupon_map: dict[str, dict] | None = None,
    ) -> None:
        self.order_history = [
            _normalize_seed_order(
                order,
                index,
                product_map=product_map,
                shop_map=shop_map,
                coupon_map=coupon_map,
            )
            for index, order in enumerate(orders, start=1)
        ]
        self.last_order = None

    def seed_state(
        self,
        payload: dict,
        product_map: dict[int, dict],
        shop_map: dict[int, dict],
        coupon_map: dict[str, dict] | None = None,
    ) -> None:
        self.cart = [
            _normalize_seed_item(item, product_map, shop_map)
            for item in payload.get("seed_cart", [])
        ]
        self.wishlist = [
            _normalize_wishlist_entry(entry, product_map, shop_map)
            for entry in payload.get("seed_wishlist", [])
        ]
        self.followed_shops = list(dict.fromkeys(payload.get("seed_followed_shops", [])))
        self.member_shops = list(dict.fromkeys(payload.get("seed_member_shops", [])))
        self.claimed_coupons = [
            coupon_id
            for coupon_id in payload.get("seed_claimed_coupons", [])
            if coupon_map is None or coupon_id in coupon_map
        ]
        self.seed_orders(
            payload.get("seed_orders", []),
            product_map=product_map,
            shop_map=shop_map,
            coupon_map=coupon_map,
        )

    # -- Checkout --

    def checkout(
        self,
        shops: list[dict],
        applied_coupon_ids: list[str],
        all_coupons: list[dict],
        mode: str = "cart",
    ) -> dict:
        """Place an order from selected cart items with full price calculation.

        Args:
            shops: All shop data (for shipping/promotions).
            applied_coupon_ids: Coupon IDs the agent chose to apply.
            all_coupons: Full coupon definitions.

        Returns:
            The order dict (also stored as last_order).
        """
        items = self.checkout_items(mode)
        if not items:
            return {}

        shop_map = {s["id"]: s for s in shops}
        coupon_map = {c["id"]: c for c in all_coupons}
        applied_coupons = [
            coupon_map[cid]
            for cid in applied_coupon_ids
            if cid in coupon_map and cid in self.claimed_coupons
        ]

        breakdown = compute_price_breakdown(items, shop_map, applied_coupons)

        order = {
            "items": list(items),
            "applied_coupons": applied_coupon_ids,
            "breakdown": breakdown,
            "final_price": breakdown["final_price"],
            "checkout_mode": mode,
        }

        order_id = len(self.order_history) + 1
        placed_at, estimated_delivery = _default_order_times(order_id, items)
        order["order_id"] = order_id
        order["fulfillment_status"] = "awaiting_shipment"
        order["placed_at_iso"] = placed_at.isoformat()
        order["placed_at_display"] = _format_datetime(placed_at)
        order["payment_confirmed_display"] = _format_datetime(placed_at + timedelta(minutes=2))
        order["estimated_delivery_display"] = _format_datetime(estimated_delivery)
        order["delivered_at_display"] = None
        order["return_window_days"] = 30
        order["price_adjustment_window_days"] = 14
        order["after_sales_requests"] = []
        self.last_order = order
        self.order_history.append(order)

        if mode == "buy_now":
            self.buy_now_items = []
        else:
            self.cart = [c for c in self.cart if not c.get("selected", True)]
        return order

    # -- Reset --

    def reset(self, full: bool = False) -> None:
        """Reset state between tasks.

        Args:
            full: If True, also clear cart. By default cart persists across tasks.
        """
        self.last_order = None
        self.buy_now_items = []
        self.wishlist = []
        self.followed_shops = []
        self.member_shops = []
        self.claimed_coupons = []
        self.order_history = []
        if full:
            self.cart = []

    def to_dict(self) -> dict:
        return {
            "cart": self.cart,
            "wishlist": self.wishlist,
            "buy_now_items": self.buy_now_items,
            "followed_shops": self.followed_shops,
            "member_shops": self.member_shops,
            "claimed_coupons": self.claimed_coupons,
            "order_history": self.order_history,
            "last_order": self.last_order,
        }


def compute_price_breakdown(
    items: list[dict],
    shop_map: dict[int, dict],
    applied_coupons: list[dict],
) -> dict:
    """Compute the full price breakdown for a set of order items.

    Delegates to :class:`cwb.ontology.rules.RuleBundle`, which is the single
    source-of-truth for pricing semantics. The signature is preserved for
    backwards compatibility with legacy seed-order normalization.
    """
    from cwb.ontology.rules import build_rulebundle

    bundle = build_rulebundle(list(shop_map.values()), applied_coupons)
    applied_ids = [c["id"] for c in applied_coupons if "id" in c]
    return bundle.compute_breakdown(items, shop_map, applied_ids)


_state = ShoppingState()


def get_state() -> ShoppingState:
    """Return the module-level shopping state singleton."""
    return _state
