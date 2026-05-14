import json
from dataclasses import asdict
from pathlib import Path

import yaml

from scripts.build_shopping_world_v2 import compile_world


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "shopping"
TASKS_PATH = REPO_ROOT / "data" / "tasks" / "shopping_tasks.yaml"


def _load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _visible_strings(value):
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, list):
        for item in value:
            yield from _visible_strings(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("_"):
                continue
            yield from _visible_strings(item)


def test_checked_in_shopping_outputs_match_v2_authoring_compiler():
    world = compile_world()

    assert _load_json("products.json") == world.products
    assert _load_json("shops.json") == world.shops
    assert _load_json("coupons.json") == world.coupons
    assert _load_json("reviews.json") == world.reviews
    assert _load_json("site_home.json") == world.site_home
    assert _load_yaml(DATA_DIR / "hidden_info.yaml") == world.hidden_info
    assert _load_yaml(TASKS_PATH) == world.tasks


def test_catalog_generator_is_deterministic_from_authoring_specs():
    first = asdict(compile_world())
    second = asdict(compile_world())

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_generated_catalog_has_runtime_contract_shape():
    products = _load_json("products.json")
    shops = _load_json("shops.json")
    coupons = _load_json("coupons.json")
    reviews = _load_json("reviews.json")
    tasks = _load_yaml(TASKS_PATH)

    assert len(products) >= 3
    assert len(shops) >= 2
    assert len(coupons) >= 1
    assert len(reviews) >= len(products) * 3
    assert len(tasks) >= 1
    for task in tasks:
        assert {"task_id", "env", "instruction", "start_url", "eval_config", "_audit"}.issubset(task)
        assert task["env"] == "shopping"

    required_product_keys = {
        "id",
        "name",
        "category",
        "shop_id",
        "specs",
        "base_price",
        "display_price",
        "subtitle",
        "shipping_summary",
        "rating_avg",
        "monthly_sold_display",
        "bullet_points",
        "product_information",
        "description_sections",
        "faq_items",
        "service_details",
        "shipping_options",
        "feature_tags",
        "comparison_attributes",
        "compatibility_tags",
    }
    for product in products:
        assert required_product_keys.issubset(product), product["id"]
        assert product["specs"], product["id"]
        assert product["bullet_points"], product["id"]
        assert product["product_information"], product["id"]

    for shop in shops:
        assert {"id", "name", "rating", "verified", "shop_sections"}.issubset(shop), shop["id"]


def test_v2_authoring_contracts_compile_without_surface_leaks():
    # compile_world runs the visibility/leak/static-pack audits before returning.
    compile_world()


def test_hidden_info_registry_references_existing_products():
    products = {product["id"] for product in _load_json("products.json")}
    hidden_info = _load_yaml(DATA_DIR / "hidden_info.yaml")

    for entry in hidden_info:
        assert set(entry["affects"]["product_ids"]).issubset(products), entry["id"]


def test_visible_copy_does_not_leak_benchmark_authoring_language():
    forbidden_phrases = [
        "future task",
        "future tasks",
        "later tasks",
        "task design",
        "artifact-prone",
        "benchmark toy catalog",
        "benchmark sandbox",
        "less benchmark-like",
        "evaluator complexity",
    ]

    visible_payloads = [
        _load_json("products.json"),
        _load_json("shops.json"),
        _load_json("site_home.json"),
        _load_json("coupons.json"),
    ]

    text_blob = "\n".join(
        string.lower()
        for payload in visible_payloads
        for string in _visible_strings(payload)
    )

    for phrase in forbidden_phrases:
        assert phrase not in text_blob
