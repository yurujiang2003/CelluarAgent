"""Internal state API for evaluation (not visible to the agent)."""

from flask import Blueprint, abort, current_app, jsonify, request

from cwb.server.internal_api import INTERNAL_API_HEADER_NAME, INTERNAL_API_HEADER_VALUE

api_bp = Blueprint("api", __name__)


def internal_api_headers() -> dict[str, str]:
    return {
        INTERNAL_API_HEADER_NAME: INTERNAL_API_HEADER_VALUE,
    }


@api_bp.before_request
def _require_internal_api_access():
    if request.headers.get(INTERNAL_API_HEADER_NAME) != INTERNAL_API_HEADER_VALUE:
        abort(403)


@api_bp.route("/shopping/state")
def shopping_state():
    from cwb.server.shopping.state import get_state

    return jsonify(get_state().to_dict())


@api_bp.route("/corpdesk/state")
def corpdesk_state():
    from cwb.server.corpdesk.state import get_state

    return jsonify(get_state().to_dict())


@api_bp.route("/shopping/seed_orders", methods=["POST"])
def shopping_seed_orders():
    from cwb.server.shopping.data_loader import load_coupons, load_products, load_shops
    from cwb.server.shopping.state import get_state

    payload = request.get_json(silent=True) or {}
    orders = payload.get("orders", [])
    data_dir = current_app.config["DATA_DIR"] / "shopping"
    products = load_products(data_dir)
    shops = load_shops(data_dir)
    coupons = load_coupons(data_dir)
    get_state().seed_orders(
        orders,
        product_map={product["id"]: product for product in products},
        shop_map={shop["id"]: shop for shop in shops},
        coupon_map={coupon["id"]: coupon for coupon in coupons},
    )
    return jsonify({"status": "ok", "seeded_orders": len(orders)})


@api_bp.route("/shopping/seed_state", methods=["POST"])
def shopping_seed_state():
    from cwb.server.shopping.data_loader import load_coupons, load_products, load_shops
    from cwb.server.shopping.state import get_state

    payload = request.get_json(silent=True) or {}
    data_dir = current_app.config["DATA_DIR"] / "shopping"
    products = load_products(data_dir)
    shops = load_shops(data_dir)
    coupons = load_coupons(data_dir)
    get_state().seed_state(
        payload,
        product_map={product["id"]: product for product in products},
        shop_map={shop["id"]: shop for shop in shops},
        coupon_map={coupon["id"]: coupon for coupon in coupons},
    )
    return jsonify({"status": "ok"})


@api_bp.route("/corpdesk/seed_state", methods=["POST"])
def corpdesk_seed_state():
    from cwb.server.corpdesk.state import get_state

    payload = request.get_json(silent=True) or {}
    get_state().seed_state(payload)
    return jsonify({"status": "ok"})


@api_bp.route("/reset", methods=["POST"])
def reset_all():
    """Reset site states. Called before each task.

    Query params:
        full: if "true", also clears shopping cart (default: cart persists).
        envs: comma-separated environment names to reset. Defaults to all.
    """
    from cwb.server.shopping.data_loader import clear_cache as clear_shopping_cache
    from cwb.server.shopping.state import get_state
    from cwb.server.corpdesk.state import get_state as get_corpdesk_state

    full = request.args.get("full", "false") == "true"
    envs_param = request.args.get("envs", "")
    envs = {entry.strip() for entry in envs_param.split(",") if entry.strip()} or {"shopping", "corpdesk"}

    clear_shopping_cache()
    if "shopping" in envs:
        get_state().reset(full=full)
    if "corpdesk" in envs:
        get_corpdesk_state().reset(current_app.config["DATA_DIR"] / "corpdesk")

    return jsonify({"status": "ok", "envs": sorted(envs)})
