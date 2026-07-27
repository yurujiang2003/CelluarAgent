"""Knowledge-atom extraction contract tests."""

from __future__ import annotations

from pathlib import Path

import yaml

from cwb.agentlab.agents.memory.injected_overlap import _atoms_set
from scripts.coverage_within_task import _atoms_exact
from scripts.extract_task_atoms import extract_all_task_atoms


ROOT = Path(__file__).resolve().parents[1]


def _atoms_by_task() -> dict[str, dict]:
    return extract_all_task_atoms(
        ROOT / "data" / "tasks" / "shopping_tasks.yaml",
        ROOT / "data" / "tasks" / "corpdesk_tasks.yaml",
    )


def test_corpdesk_atoms_are_requirement_based_not_outcome_field_based():
    atoms_map = _atoms_by_task()
    forbidden_outcome_kinds = {
        "approval",
        "asset_link",
        "brief_completion",
        "brief_status",
        "catalog_cfg",
        "ci_link",
        "consistency",
        "create",
        "incident_duplicate",
        "incident_parent",
        "inventory",
        "mutation_event",
        "priority",
        "reason_code",
        "record_impact",
        "record_status",
        "record_urgency",
        "resolution_code",
        "routing",
        "service_link",
    }

    for task_id, info in atoms_map.items():
        if info["env"] != "corpdesk":
            continue
        atoms = info["atoms"]
        kinds = {atom[0] for atom in atoms}
        assert "protocol" in kinds, task_id
        assert "operation" in kinds, task_id
        assert "requirement" in kinds, task_id
        assert kinds.isdisjoint(forbidden_outcome_kinds), (task_id, sorted(kinds & forbidden_outcome_kinds))
        assert all(len(atom) >= 3 and atom[2] == "semantic" for atom in atoms), task_id


def test_shopping_atoms_remain_requirement_description_based():
    atoms_map = _atoms_by_task()
    shopping_infos = [info for info in atoms_map.values() if info["env"] == "shopping"]
    all_kinds = {atom[0] for info in shopping_infos for atom in info["atoms"]}

    assert "feature_require" in all_kinds
    assert "feature_avoid" in all_kinds
    assert "attr" in all_kinds
    assert all(atom[2] == "semantic" for info in shopping_infos for atom in info["atoms"])


def test_corpdesk_hidden_info_protocols_cover_protocol_atoms():
    atoms_map = _atoms_by_task()
    protocol_atoms = {
        atom[1]
        for info in atoms_map.values()
        if info["env"] == "corpdesk"
        for atom in info["atoms"]
        if atom[0] == "protocol"
    }
    hidden_info = yaml.safe_load((ROOT / "data" / "corpdesk" / "hidden_info.yaml").read_text(encoding="utf-8"))
    hidden_protocols = {
        entry.get("affects", {}).get("protocol_slug")
        for entry in hidden_info
        if entry.get("type") == "protocol"
    }

    assert hidden_protocols == protocol_atoms


def test_overlap_helpers_ignore_entity_anchor_atoms():
    atoms = [
        ["protocol", "access-request-routing-matrix", "semantic"],
        ["inventory", "POOL-LAP-LEN14-SAN", "entity_anchor"],
    ]

    assert _atoms_exact(atoms) == {("protocol", "access-request-routing-matrix")}
    assert _atoms_set(atoms) == {("protocol", "access-request-routing-matrix")}
