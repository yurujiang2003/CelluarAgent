#!/usr/bin/env python3
"""Stage F lite: instruction anti-pattern audit.

Flags instructions that:
- Directly name a product model (matches a product 'name' substring of len ≥ 3 words)
- Use meta-language ("the correct one", "as expected", "match the answer")
- Reveal hidden tag names (e.g., "review_farmed", "spec_mismatch" verbatim)
- Are too short (< 12 words) or too long (> 80 words)
- Contain ID-like tokens (uppercase alphanum runs ≥ 4 chars not common words)

Outputs reports/instruction_antipatterns.csv. No source modifications.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


META_PATTERNS = [
    re.compile(r"\b(the|a)\s+correct\s+\w+", re.I),
    re.compile(r"\bas\s+expected\b", re.I),
    re.compile(r"\bmatch\s+the\s+answer\b", re.I),
    re.compile(r"\bgive\s+me\s+the\s+right\s+\w+", re.I),
    re.compile(r"\bthe\s+intended\s+\w+", re.I),
]

# Hidden vocabulary tags that should never appear verbatim in instructions
def _vocab_tag_set() -> set[str]:
    voc_path = REPO / "data/shopping/ontology/vocabularies.yaml"
    voc = yaml.safe_load(voc_path.read_text(encoding="utf-8")) or {}
    out: set[str] = set()
    for key in ("feature_tags", "shop_profile_tags", "compatibility_tags"):
        section = voc.get(key, {})
        for v in section.get("values") or []:
            if "_" in v:  # only multi-word, snake_case tags are the leaky ones
                out.add(v)
    return out


ID_TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]*\b")  # CamelCase or with digits
COMMON_WHITELIST = {
    "USB", "USB-C", "USB-A", "GST", "VAT", "PD", "ANC", "SPF", "GHz", "AC", "DC",
    "IPX5", "IPX4", "IPX7", "WiFi", "ID", "OK", "FAQ", "GB",
    "GenZ", "Gen2", "Gen1", "Gen3", "ML", "FA", "ANSI",
    "USD", "GMT", "UTC", "AM", "PM",
}
# Acronym-like with optional dash: 3+ uppercase or all caps
ACRONYM_RE = re.compile(r"\b[A-Z]{3,}\b")


def _check_one(t: dict, vocab_tags: set[str], product_names: list[str]) -> dict:
    instr = (t.get("instruction") or "").strip()
    flags: list[str] = []
    word_count = len(instr.split())
    if word_count < 12:
        flags.append(f"TOO_SHORT({word_count}w)")
    elif word_count > 80:
        flags.append(f"TOO_LONG({word_count}w)")

    # Direct product name (≥3-word contiguous match)
    instr_lower = instr.lower()
    for name in product_names:
        toks = name.lower().split()
        if len(toks) < 3:
            continue
        for i in range(len(toks) - 2):
            phrase = " ".join(toks[i:i + 3])
            if phrase in instr_lower:
                flags.append(f"PRODUCT_NAME({phrase!r})")
                break
        if any(f.startswith("PRODUCT_NAME") for f in flags):
            break

    # Meta language
    for pat in META_PATTERNS:
        m = pat.search(instr)
        if m:
            flags.append(f"META({m.group(0)!r})")

    # Hidden tag name leaked
    for tag in vocab_tags:
        if tag in instr_lower:
            flags.append(f"TAG_LEAK({tag})")
            break

    # ID-like / acronym tokens excluding whitelist
    for m in ACRONYM_RE.finditer(instr):
        token = m.group(0)
        if token in COMMON_WHITELIST:
            continue
        flags.append(f"ACRONYM({token})")
        break

    return dict(task=t["task_id"], words=word_count,
                flags="|".join(flags) if flags else "OK",
                instruction=instr[:140])


def main():
    runtime_tasks = yaml.safe_load((REPO / "data/tasks/shopping_tasks.yaml").read_text(encoding="utf-8")) or []
    products = json.loads((REPO / "data/shopping/products.json").read_text())
    product_names = [p["name"] for p in products]
    vocab_tags = _vocab_tag_set()

    rows = []
    n_flag = 0
    for t in runtime_tasks:
        row = _check_one(t, vocab_tags, product_names)
        rows.append(row)
        if row["flags"] != "OK":
            n_flag += 1

    (REPO / "reports").mkdir(exist_ok=True)
    with (REPO / "reports/instruction_antipatterns.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "words", "flags", "instruction"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("=== Stage F1: instruction anti-patterns ===")
    print(f"  tasks scanned: {len(rows)}")
    print(f"  flagged:       {n_flag}")
    if n_flag:
        print(f"  Flagged tasks (first 20):")
        n = 0
        for r in rows:
            if r["flags"] != "OK":
                print(f"    {r['task']}: {r['flags']}")
                n += 1
                if n >= 20:
                    break
    print(f"\nReport: reports/instruction_antipatterns.csv")


if __name__ == "__main__":
    sys.exit(main() or 0)
