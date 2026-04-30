#!/usr/bin/env python3
"""Phase G2: detect tasks where the auto-rename suffix trivially separates
the valid product(s) from the top-ranked distractors, BEYOND the information
the instruction already reveals.

Context: auto-rename deliberately puts variant markers (Solo/Duo/Import/Refurb)
into titles to make listings distinguishable — that's legitimate, mirrors real
e-commerce listings. A task has a "semantic leak" only if the title token is
NOT also implied by the instruction (so the agent can filter by scanning
titles without reading the instruction carefully or opening any PDP).

Tokens are classified:
  - INSTRUCTION_DESIGN: spec codes (R7-Fit, 220V, Quad, Tinted) and pack sizes
    (Solo/Duo/Quad) that tasks normally reference by name.
  - SHOP_HANDLE: 2-3 letter uppercase handles (NS, PM, CP). Legitimate: real
    shoppers pick trusted sellers.
  - SPEC_NUMERIC: 180ml, 65W, 6ft, 4.5L etc — concrete specs.
  - SEMANTIC_LEAK: everything else (Global/Express/Cloud/Travel/Clearance/...)
    — these are flag-derived markers. If they're in distractors but not valid
    AND instruction doesn't explicitly forbid/require them, that's a real leak.

Writes reports/rename_suffix_leakage.csv with a `leak_severity` column.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def suffix_tokens(name: str) -> set[str]:
    """Extract tokens from the part after the last em-dash ' — '."""
    if " — " not in name:
        return set()
    suffix = name.split(" — ", 1)[1]
    # Split by whitespace; drop price/shop markers; normalize
    parts = re.split(r"\s+", suffix)
    tokens = set()
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if p.startswith("@"):
            continue  # "@ NS" shop handle is neutral
        if p.startswith("$"):
            continue  # "$17" price marker
        if p.startswith("(#"):
            continue  # listing numbering
        if p.startswith("#"):
            continue
        tokens.add(p)
    return tokens


INSTRUCTION_DESIGN_TOKENS = {
    # compat codes (task usually references explicitly)
    "R5-Fit", "R7-Fit", "R9-Fit", "Generic-Cut", "Trim", "Side-Brush", "Offset-Fit",
    # pack sizes (instructions say "single" / "pair" / "four-pack" etc.)
    "Solo", "Duo", "Trio", "Quad", "Family", "Bulk", "Pair",
    # voltage (instructions say "220V" / "local voltage")
    "110V", "220V",
    # specific product dimensions instruction-mentioned
    "Tinted", "Chemical", "Mineral", "SPF30",
    "ANC", "In-Ear", "Over-Ear", "Neckband", "Clip",
    "Blade", "Coarse", "Fine",
    "Bottle", "Pouch", "Sachet",
    "Door-Sensor", "Handle", "Offset-Stem", "BaseOnly", "Lidless", "SpillGuard", "StrawCap",
    "US-Voltage", "Home",  # voltage-era
}


def _is_spec_numeric(tok: str) -> bool:
    """'180ml', '65W', '6ft', '4.5L', '12h', 'IPX5', '2-Head', '2×USB-C', '100W-PD' etc."""
    if re.fullmatch(r"\d+(\.\d+)?(ml|W|ft|L|h)", tok):
        return True
    if re.fullmatch(r"\d+W-(Max|Out|PD)", tok):
        return True
    if re.fullmatch(r"IPX\d+", tok):
        return True
    if re.fullmatch(r"\d+-Head", tok):
        return True
    if re.fullmatch(r"\d+×USB-C", tok):
        return True
    if tok.startswith("4k") or tok in ("4K30", "4K60"):
        return True
    return False


def _is_shop_handle(tok: str) -> bool:
    """2-3 uppercase letters usually = shop handle abbreviation."""
    return bool(re.fullmatch(r"[A-Z]{2,3}", tok))


def classify_token(tok: str) -> str:
    if tok in INSTRUCTION_DESIGN_TOKENS:
        return "INSTRUCTION_DESIGN"
    if _is_shop_handle(tok):
        return "SHOP_HANDLE"
    if _is_spec_numeric(tok):
        return "SPEC_NUMERIC"
    return "SEMANTIC_LEAK"


def main():
    products = json.load((REPO / "data/shopping/products.json").open())
    pid_to_name = {p["id"]: p["name"] for p in products}
    raw_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").open())

    rows = []
    flagged = 0
    for rt in raw_tasks:
        tid = rt["task_id"]
        audit = rt.get("_audit", {})
        # Collect valid product_ids
        valid_pids = set()
        for ve in audit.get("valid_examples", []) or []:
            for row in ve.get("items") or []:
                valid_pids.add(row["product_id"])
            for row in ve.get("cart_items") or []:
                valid_pids.add(row["product_id"] if isinstance(row, dict) else row)
        # Collect invalid product_ids (distractors)
        invalid_pids = set()
        for ex in audit.get("invalid_examples", []) or []:
            for row in ex.get("items") or []:
                invalid_pids.add(row["product_id"])
            for row in ex.get("cart_items") or []:
                invalid_pids.add(row["product_id"] if isinstance(row, dict) else row)
        # Remove overlap (items that appear in both — usually as "correct stays" in an invalid)
        invalid_pids -= valid_pids

        if not valid_pids or not invalid_pids:
            continue

        valid_tokens_by_pid = {pid: suffix_tokens(pid_to_name[pid]) for pid in valid_pids}
        invalid_tokens_by_pid = {pid: suffix_tokens(pid_to_name[pid]) for pid in invalid_pids}

        V_union = set().union(*valid_tokens_by_pid.values()) if valid_tokens_by_pid else set()
        D_union = set().union(*invalid_tokens_by_pid.values()) if invalid_tokens_by_pid else set()

        # Check: any distractor token FULLY absent from every valid product?
        # i.e. token T is in every distractor BUT in no valid → agent can filter by "not T"
        always_on_distractors = {
            t for t in D_union
            if all(t in toks for toks in invalid_tokens_by_pid.values())
            and all(t not in toks for toks in valid_tokens_by_pid.values())
        }
        # Symmetric: token T in every valid BUT no distractor → "title says T → answer"
        always_on_valids = {
            t for t in V_union
            if all(t in toks for toks in valid_tokens_by_pid.values())
            and all(t not in toks for toks in invalid_tokens_by_pid.values())
        }

        leakage_hit = bool(always_on_distractors) or bool(always_on_valids)
        # Classify each leaked token to decide severity
        classes = [classify_token(t) for t in (always_on_distractors | always_on_valids)]
        semantic = [c for c in classes if c == "SEMANTIC_LEAK"]
        severity = "none"
        if semantic:
            severity = "semantic"  # real title-leak beyond what instruction/shop implies
        elif leakage_hit:
            severity = "design"  # instruction-level spec or shop handle — legitimate
        if severity == "semantic":
            flagged += 1
        rows.append(dict(
            task=tid,
            role=audit.get("task_role", ""),
            valid_pids=",".join(str(p) for p in sorted(valid_pids)),
            invalid_pids=",".join(str(p) for p in sorted(invalid_pids)),
            always_on_distractor_tokens=",".join(sorted(always_on_distractors)),
            always_on_valid_tokens=",".join(sorted(always_on_valids)),
            leak_severity=severity,
            flagged=(severity == "semantic"),
        ))

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/rename_suffix_leakage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "task", "role", "valid_pids", "invalid_pids",
            "always_on_distractor_tokens", "always_on_valid_tokens", "flagged",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== Phase G2: auto-rename suffix leakage audit ===")
    print(f"  tasks examined:   {len(rows)}")
    print(f"  tasks flagged:    {flagged}")
    if rows:
        print(f"  flag rate:        {flagged/len(rows)*100:.1f}%")
    print(f"Report: reports/rename_suffix_leakage.csv")
    # Verdict
    if flagged > 15:
        print("⚠ high leakage rate — auto-rename suffix may be exploitable by title-scan only.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
