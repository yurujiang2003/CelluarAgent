"""Extract per-task knowledge atom annotations from task YAMLs.

An atom is a ``(kind, key)`` tuple representing transferable task knowledge,
not an incidental canonical answer. The extraction rule is deliberately
requirement-based in both environments:

* Shopping atoms come from each evaluator description and predicate name,
  because those descriptions encode the product/shop constraints the task
  asks the agent to satisfy.
* CorpDesk atoms come from ``_audit.target_knowledge`` plus requirement-level
  operation/preserve constraints. They do not come from final state evaluator
  fields such as ``record_status`` or literal target ids, because those are
  outcome checks rather than reusable knowledge.

The output shape remains ``[kind, key, flavor]`` for compatibility. Downstream
coverage/relevance code should use only atoms whose ``flavor`` is ``semantic``.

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
# Atom flavor classification. "semantic" atoms are transferable task
# requirements. "entity_anchor" atoms are literal ids that should not be used
# for cross-task coverage/relevance or overlap-ranked intervention selection.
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


def _normalize_key(value: object) -> str:
    """Normalize free-text requirement phrases into stable atom keys."""

    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "empty"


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


def _corpdesk_preserve_atoms(task: dict) -> list[tuple[str, str]]:
    """Extract explicit preserve constraints from requirement-level evaluators.

    These are not final outcomes; they express task requirements such as
    preserving ``reason_code`` or leaving incident relation fields null.
    """

    atoms: list[tuple[str, str]] = []
    for cfg in task.get("eval") or []:
        if cfg.get("evaluator") != "NoExtraWorkEvaluator":
            continue
        for lock in cfg.get("locked_fields") or []:
            for field in sorted((lock.get("fields") or {}).keys()):
                atoms.append(("preserve_field", str(field)))
    return atoms


def _corpdesk_atoms_for_task(task: dict) -> list[tuple[str, str]]:
    atoms: list[tuple[str, str]] = []
    audit = task.get("_audit") or {}

    protocol = audit.get("decisive_protocol")
    if isinstance(protocol, str) and protocol:
        atoms.append(("protocol", protocol))

    for item in audit.get("target_knowledge") or []:
        if not isinstance(item, str) or not item.strip():
            continue
        if protocol and item == protocol:
            continue
        atoms.append(("requirement", _normalize_key(item)))

    action_type = audit.get("action_type")
    if isinstance(action_type, str) and action_type:
        atoms.append(("operation", action_type))

    atoms.extend(_corpdesk_preserve_atoms(task))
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


def _is_transferable_atom(atom: list | tuple) -> bool:
    return len(atom) < 3 or atom[2] == "semantic"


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
                "n_transferable_atoms", "n_distinct_kinds", "atom_kinds",
            ]
        )
        for task_id, info in sorted(atoms_map.items()):
            atoms = info["atoms"]
            kinds = sorted({a[0] for a in atoms})
            n_sem = sum(1 for a in atoms if (len(a) >= 3 and a[2] == "semantic"))
            n_ent = sum(1 for a in atoms if (len(a) >= 3 and a[2] == "entity_anchor"))
            n_transferable = sum(1 for a in atoms if _is_transferable_atom(a))
            writer.writerow(
                [
                    info["env"],
                    task_id,
                    len(atoms),
                    n_sem,
                    n_ent,
                    n_transferable,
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
    n_transferable_total: Counter[str] = Counter()
    distinct_atoms: dict[str, set[tuple[str, str]]] = {}
    for info in atoms_map.values():
        by_env[info["env"]] += 1
        n_atoms_total[info["env"]] += len(info["atoms"])
        for a in info["atoms"]:
            distinct_atoms.setdefault(info["env"], set()).add((a[0], a[1]))
            if _is_transferable_atom(a):
                n_transferable_total[info["env"]] += 1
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
            f"(transferable={n_transferable_total[env]}, semantic={n_sem_total[env]}, "
            f"entity_anchor={n_ent_total[env]}, "
            f"avg {avg:.1f}/task), "
            f"{len(distinct_atoms[env])} distinct atoms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
