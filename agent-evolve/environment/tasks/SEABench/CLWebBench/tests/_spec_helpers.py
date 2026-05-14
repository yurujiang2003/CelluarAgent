"""Test-only helpers for authoring PropertySpec / LogicalSpec checks.

Runtime evaluator and YAML task pack accept only the canonical spec
schema. These helpers let legacy-style test fixtures be migrated with
minimal edits via :func:`migrate_checks`.
"""

from __future__ import annotations

from cwb.evaluation.shopping_spec import legacy_check_to_spec_dict


def migrate_checks(checks: list[dict]) -> list[dict]:
    """Convert a list of legacy ``{field, operator, value}`` dicts (or spec
    dicts, which pass through unchanged) to canonical spec dicts."""
    return [legacy_check_to_spec_dict(c) for c in checks]


def spec_leaf(namespace: str, predicate: str, *, must_pass: bool = False, **params) -> dict:
    """Shortcut: build a leaf PropertySpec dict for tests."""
    out: dict = {"namespace": namespace, "predicate": predicate, "params": dict(params)}
    if must_pass:
        out["must_pass"] = True
    return out


def spec_logical(op: str, *children: dict, must_pass: bool = False, description: str = "") -> dict:
    """Shortcut: build a LogicalSpec dict for tests."""
    out: dict = {"logical": op, "of": list(children)}
    if must_pass:
        out["must_pass"] = True
    if description:
        out["description"] = description
    return out


__all__ = ["migrate_checks", "spec_leaf", "spec_logical", "legacy_check_to_spec_dict"]
