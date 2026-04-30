"""Load CorpDesk seed data from JSON files into memory."""

import json
from pathlib import Path


_cache: dict[str, object] = {}


def _load_json(path: Path) -> object:
    key = str(path)
    if key not in _cache:
        _cache[key] = json.loads(path.read_text(encoding="utf-8"))
    return _cache[key]


def clear_cache() -> None:
    _cache.clear()


def load_employees(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "employees.json")


def load_teams(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "teams.json")


def load_services(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "services.json")


def load_assets(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "assets.json")


def load_cmdb_relationships(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "cmdb_relationships.json")


def load_catalog_items(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "catalog_items.json")


def load_knowledge_articles(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "knowledge_articles.json")


def load_requests_seed(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "requests_seed.json")


def load_incidents_seed(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "incidents_seed.json")


def load_approvals_seed(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "approvals_seed.json")


def load_inventory(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "inventory.json")


def load_maintenance_windows(data_dir: Path) -> list[dict]:
    return _load_json(data_dir / "maintenance_windows.json")
