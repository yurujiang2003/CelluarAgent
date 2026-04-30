"""Extract per-task atom annotations from the shopping and corpdesk task YAMLs.

An ``atom`` is a ``(kind, key)`` tuple derived from the structured fields of
each task's evaluation checks. We do NOT use the coarse ``_audit.task_role``
or ``_audit.module`` fields as the primary atom signal — those identify task
families, not the specific knowledge a task actually requires.

For shopping the atoms come from each ``eval_config.checks[*].params.description``
plus the top-level predicate name. For corpdesk we walk the evaluator stack
(``RecordStateEvaluator`` / ``CreatedRecordSetEvaluator`` / ``RelatedRecordEvaluator``
/ ``RecordSetStateEvaluator``) and pull the field/operator/value triples; we
also fold in ``_audit.decisive_protocol`` (every corpdesk task has one) as a
``("protocol", slug)`` atom so that protocol-level overlap is captured.

Outputs ``analysis/task_atoms.json`` (mapping task_id -> {env, atoms}) and
``analysis/task_atoms_summary.csv`` (one row per task with size summary).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import yaml

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# atom_flavor classification (per the Round 2 grouping rules in
# analysis/atom_kind_groups.yaml). "entity_anchor" atoms are literal
# entity IDs (APR-XXXX, AST-XXXX, INC-XXXXX, POOL-XXXXX, ...) that don't
# transfer cross-task as semantic knowledge.
# ---------------------------------------------------------------------------

# Per-kind entity-ID regex. A (kind, key) tuple is entity_anchor IFF the key
# matches the corresponding regex; sentinel values like "any", "empty",
# "null" stay as semantic.
_ENTITY_ID_REGEX: dict[str, re.Pattern[str]] = {
    "asset_link":         re.compile(r"^AST-[A-Z0-9-]+$"),
    "ci_link":            re.compile(r"^CI-[A-Z0-9-]+$"),
    "service_link":       re.compile(r"^SVC-[A-Z0-9-]+$"),
    "incident_duplicate": re.compile(r"^INC-\d+$"),
    "incident_parent":    re.compile(r"^INC-\d+$"),
    "inventory":          re.compile(r"^POOL-[A-Z0-9-]+$"),
    "approval":           re.compile(r"^APR-\d+$"),
}


def classify_flavor(kind: str, key: str) -> str:
    pat = _ENTITY_ID_REGEX.get(kind)
    if pat is not None and pat.match(str(key)):
        return "entity_anchor"
    return "semantic"


# ---------------------------------------------------------------------------
# Shopping atom extraction
# ---------------------------------------------------------------------------


_SHOPPING_DESCRIPTION_RULES: list[tuple[str, str, bool]] = [
    # (description_key, atom_kind, is_list_value)
    ("shop_profile_tags_not_any", "shop_avoid", True),
    ("shop_profile_tags_any", "shop_require", True),
    ("shop_profile_tags_all", "shop_require", True),
    ("feature_tags_any", "feature_require", True),
    ("feature_tags_all", "feature_require", True),
    ("feature_tags_not_any", "feature_avoid", True),
    ("compatibility_tags_any", "compat_require", True),
    ("compatibility_tags_all", "compat_require", True),
    ("compatibility_tags_not_any", "compat_avoid", True),
    ("condition_not_any", "condition_avoid", True),
]

_SHOPPING_PREDICATE_RULES: dict[str, tuple[str, str]] = {
    "coupons_fully_applied": ("coupon", "optimal"),
    "coupons_is_optimal_price": ("coupon", "optimal"),
    "coupons_used_at_least_one_applicable": ("coupon", "any"),
    "coupons_not_used": ("coupon", "none"),
    "coupons_optimal_count_credit": ("coupon", "optimal_count"),
    "final_price_le": ("budget", "cap"),
    "final_price_ge": ("budget", "floor"),
    "order_is_cheapest_satisfying": ("price", "cheapest"),
    "shipping_days_le": ("shipping", "fast"),
}


def _walk_check_leaves(check: dict) -> Iterable[dict]:
    """Yield every PropertySpec leaf inside a (possibly nested) check dict."""
    if not isinstance(check, dict):
        return
    if "logical" in check:
        for child in check.get("of", []) or []:
            yield from _walk_check_leaves(child)
    elif "namespace" in check or "predicate" in check:
        yield check


def _atoms_from_description(description: dict) -> list[tuple[str, str]]:
    atoms: list[tuple[str, str]] = []
    if not isinstance(description, dict):
        return atoms
    for key, kind, is_list in _SHOPPING_DESCRIPTION_RULES:
        value = description.get(key)
        if value is None:
            continue
        if is_list:
            for item in value:
                atoms.append((kind, str(item)))
        else:
            atoms.append((kind, str(value)))
    # Scalar conditions
    if isinstance(description.get("condition"), str):
        atoms.append(("condition_require", description["condition"]))
    if description.get("shop_verified") is True:
        atoms.append(("shop_require", "verified"))
    # Comparison attributes: track the attribute names that are constrained.
    for ca in description.get("comparison_attributes") or []:
        if isinstance(ca, dict) and isinstance(ca.get("attribute"), str):
            atoms.append(("attr", ca["attribute"]))
    # Nested order-spec descriptions (used by order_matches_description /
    # order_is_cheapest_satisfying when value is a dict).
    for nested_key in (
        "all_items_match",
        "contains_product_matching",
        "not_contains_product_matching",
    ):
        nested = description.get(nested_key)
        if isinstance(nested, dict):
            atoms.extend(_atoms_from_description(nested))
    for child in description.get("contains_products") or []:
        if isinstance(child, dict):
            atoms.extend(_atoms_from_description(child))
    return atoms


def _shopping_atoms_for_task(task: dict) -> list[tuple[str, str]]:
    atoms: list[tuple[str, str]] = []
    eval_config = task.get("eval_config") or {}
    checks = eval_config.get("checks") or []
    for check in checks:
        for leaf in _walk_check_leaves(check):
            predicate = leaf.get("predicate")
            params = leaf.get("params") or {}
            description = params.get("description")
            if isinstance(description, dict):
                atoms.extend(_atoms_from_description(description))
            value = params.get("value")
            if isinstance(value, dict):  # order_is_cheapest_satisfying with dict value
                atoms.extend(_atoms_from_description(value))
            mapping = _SHOPPING_PREDICATE_RULES.get(predicate)
            if mapping is not None:
                atoms.append(mapping)
    return atoms


# ---------------------------------------------------------------------------
# CorpDesk atom extraction
# ---------------------------------------------------------------------------


_CORPDESK_FIELD_RULES: dict[str, str] = {
    # field name -> atom_kind (atom key formed from the value)
    "approval_status": "approval",
    "approval_chain": "approval",
    "approval_ids": "approval",
    "record_priority": "priority",
    "record_assignee_team": "routing",
    "record_status": "record_status",
    "record_impact": "record_impact",
    "record_urgency": "record_urgency",
    "linked_service_id": "service_link",
    "linked_asset_ids": "asset_link",
    "linked_ci_ids": "ci_link",
    "duplicate_of": "incident_duplicate",
    "parent_record_id": "incident_parent",
    "source_inventory_pool": "inventory",
    "reason_code": "reason_code",
    "resolution_code": "resolution_code",
    "lead_time_days": "lead_time",
    "status": "brief_status",
    "completion_code": "brief_completion",
}


def _corpdesk_atoms_for_check(check: dict) -> list[tuple[str, str]]:
    atoms: list[tuple[str, str]] = []
    field = check.get("field") or ""
    operator = check.get("operator")
    value = check.get("value")

    if field.startswith("catalog_config."):
        sub = field.split(".", 1)[1]
        if isinstance(value, (str, int, float, bool)):
            atoms.append(("catalog_cfg", f"{sub}={value}"))
        else:
            atoms.append(("catalog_cfg", sub))
        return atoms

    kind = _CORPDESK_FIELD_RULES.get(field)
    if kind is None:
        # Unrecognized field: still emit a generic atom so we can audit later.
        if field:
            atoms.append(("field", field))
        return atoms

    # For list-valued operators emit one atom per element.
    if isinstance(value, list):
        if not value:
            atoms.append((kind, "empty"))
        else:
            for item in value:
                atoms.append((kind, str(item)))
    elif value is None:
        atoms.append((kind, "null"))
    else:
        atoms.append((kind, str(value)))
    return atoms


def _corpdesk_atoms_from_evaluator(cfg: dict) -> list[tuple[str, str]]:
    atoms: list[tuple[str, str]] = []
    name = cfg.get("evaluator", "")
    if name in {"RecordStateEvaluator", "BriefStateEvaluator"}:
        for check in cfg.get("checks") or []:
            atoms.extend(_corpdesk_atoms_for_check(check))
    elif name in {"RelatedRecordEvaluator", "RecordSetStateEvaluator"}:
        for record in cfg.get("records") or []:
            for check in record.get("checks") or []:
                atoms.extend(_corpdesk_atoms_for_check(check))
    elif name == "CreatedRecordSetEvaluator":
        for expected in cfg.get("expected_creates") or []:
            matcher = expected.get("matcher") or {}
            ev_type = matcher.get("event_type")
            if isinstance(ev_type, str) and ev_type.startswith("create_"):
                atoms.append(("create", ev_type[len("create_"):]))
            elif isinstance(ev_type, str):
                atoms.append(("event", ev_type))
            for check in expected.get("checks") or []:
                atoms.extend(_corpdesk_atoms_for_check(check))
    elif name == "ConsistencyEvaluator":
        for rule_cfg in cfg.get("rules") or []:
            rule = rule_cfg.get("rule")
            if rule:
                atoms.append(("consistency", rule))
    elif name == "ForbiddenMutationEvaluator":
        for matcher in cfg.get("forbidden") or []:
            ev_type = matcher.get("event_type")
            if ev_type:
                atoms.append(("forbid", ev_type))
    elif name == "TouchedRecordScopeEvaluator":
        # The allowed_record_ids are very task-specific (e.g. REQ-11000) and
        # don't generalize across tasks, so we don't emit them as atoms.
        pass
    elif name == "NoMutationEvaluator":
        atoms.append(("mutation", "none"))
    elif name == "FinishEventEvaluator":
        # Every task expects a finish event; not informative as an atom.
        pass
    elif name == "MutationEventEvaluator":
        for matcher in cfg.get("required") or []:
            ev_type = matcher.get("event_type")
            if ev_type:
                atoms.append(("mutation_event", ev_type))
    return atoms


def _corpdesk_atoms_for_task(task: dict) -> list[tuple[str, str]]:
    atoms: list[tuple[str, str]] = []
    for cfg in task.get("eval") or []:
        atoms.extend(_corpdesk_atoms_from_evaluator(cfg))
    audit = task.get("_audit") or {}
    protocol = audit.get("decisive_protocol")
    if isinstance(protocol, str) and protocol:
        atoms.append(("protocol", protocol))
    return atoms


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _dedupe(atoms: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for a in atoms:
        if a in seen:
            continue
        seen.add(a)
        out.append(a)
    return out


def _attach_flavor(atoms: list[tuple[str, str]]) -> list[list[str]]:
    """Convert (kind, key) tuples to [kind, key, flavor] 3-lists."""
    return [[k, v, classify_flavor(k, v)] for (k, v) in atoms]


def extract_all_task_atoms(
    shopping_path: Path,
    corpdesk_path: Path,
) -> dict[str, dict]:
    out: dict[str, dict] = {}

    shopping = yaml.safe_load(shopping_path.read_text(encoding="utf-8")) or []
    for task in shopping:
        task_id = task.get("task_id")
        if not task_id:
            continue
        atoms = _dedupe(_shopping_atoms_for_task(task))
        out[task_id] = {"env": "shopping", "atoms": _attach_flavor(atoms)}

    corpdesk = yaml.safe_load(corpdesk_path.read_text(encoding="utf-8")) or []
    for task in corpdesk:
        task_id = task.get("task_id")
        if not task_id:
            continue
        atoms = _dedupe(_corpdesk_atoms_for_task(task))
        out[task_id] = {"env": "corpdesk", "atoms": _attach_flavor(atoms)}

    return out


def write_summary_csv(atoms_map: dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "env", "task_id", "n_atoms", "n_semantic_atoms", "n_entity_anchor_atoms",
                "n_distinct_kinds", "atom_kinds",
            ]
        )
        for task_id, info in sorted(atoms_map.items()):
            atoms = info["atoms"]
            kinds = sorted({a[0] for a in atoms})
            n_sem = sum(1 for a in atoms if (len(a) >= 3 and a[2] == "semantic"))
            n_ent = sum(1 for a in atoms if (len(a) >= 3 and a[2] == "entity_anchor"))
            writer.writerow(
                [
                    info["env"],
                    task_id,
                    len(atoms),
                    n_sem,
                    n_ent,
                    len(kinds),
                    ";".join(kinds),
                ]
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--shopping-yaml",
        type=Path,
        default=ROOT / "data" / "tasks" / "shopping_tasks.yaml",
    )
    p.add_argument(
        "--corpdesk-yaml",
        type=Path,
        default=ROOT / "data" / "tasks" / "corpdesk_tasks.yaml",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "analysis" / "task_atoms.json",
    )
    p.add_argument(
        "--out-summary-csv",
        type=Path,
        default=ROOT / "analysis" / "task_atoms_summary.csv",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    atoms_map = extract_all_task_atoms(args.shopping_yaml, args.corpdesk_yaml)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(atoms_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_summary_csv(atoms_map, args.out_summary_csv)

    by_env: Counter[str] = Counter()
    n_atoms_total: Counter[str] = Counter()
    n_sem_total: Counter[str] = Counter()
    n_ent_total: Counter[str] = Counter()
    distinct_atoms: dict[str, set[tuple[str, str]]] = {}
    for info in atoms_map.values():
        by_env[info["env"]] += 1
        n_atoms_total[info["env"]] += len(info["atoms"])
        for a in info["atoms"]:
            distinct_atoms.setdefault(info["env"], set()).add((a[0], a[1]))
            if len(a) >= 3:
                if a[2] == "semantic":
                    n_sem_total[info["env"]] += 1
                elif a[2] == "entity_anchor":
                    n_ent_total[info["env"]] += 1

    print(f"Wrote {args.out_json} ({len(atoms_map)} tasks)")
    print(f"Wrote {args.out_summary_csv}")
    for env in sorted(by_env):
        avg = n_atoms_total[env] / by_env[env]
        print(
            f"  {env}: {by_env[env]} tasks, "
            f"{n_atoms_total[env]} atom occurrences "
            f"(semantic={n_sem_total[env]}, entity_anchor={n_ent_total[env]}, "
            f"avg {avg:.1f}/task), "
            f"{len(distinct_atoms[env])} distinct atoms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
