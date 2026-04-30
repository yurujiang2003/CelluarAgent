"""Load seed data from JSON files into memory."""

import json
from pathlib import Path


_cache: dict[str, object] = {}


def _load_json(path: Path) -> object:
    """Load a JSON file with caching."""
    key = str(path)
    if key not in _cache:
        _cache[key] = json.loads(path.read_text(encoding="utf-8"))
    return _cache[key]


def clear_cache() -> None:
    """Clear the data cache (useful for testing)."""
    _cache.clear()


def load_products(data_dir: Path) -> list[dict]:
    """Load product catalog.

    Args:
        data_dir: Path to the shopping data directory (e.g. data/shopping/).

    Returns:
        List of product dicts.
    """
    return _load_json(data_dir / "products.json")


def load_shops(data_dir: Path) -> list[dict]:
    """Load shop information.

    Args:
        data_dir: Path to the shopping data directory.

    Returns:
        List of shop dicts.
    """
    return _load_json(data_dir / "shops.json")


def load_reviews(data_dir: Path) -> list[dict]:
    """Load product reviews.

    Args:
        data_dir: Path to the shopping data directory.

    Returns:
        List of review dicts. Fields prefixed with _ are metadata
        and should not be exposed to the agent.
    """
    return _load_json(data_dir / "reviews.json")


def load_coupons(data_dir: Path) -> list[dict]:
    """Load coupon definitions.

    Args:
        data_dir: Path to the shopping data directory.

    Returns:
        List of coupon dicts.
    """
    return _load_json(data_dir / "coupons.json")


def load_site_home(data_dir: Path) -> dict:
    """Load homepage/search configuration."""
    return _load_json(data_dir / "site_home.json")
