"""Guardrails for English-only shopping surface content."""

import re
from pathlib import Path


def test_shopping_surface_text_is_english_only():
    root = Path(__file__).resolve().parents[1]
    visible_roots = [
        root / "data" / "shopping",
        root / "cwb" / "server" / "shopping",
    ]
    han_pattern = re.compile(r"[\u4e00-\u9fff]")
    checked_suffixes = {".json", ".html", ".css", ".py"}

    offenders = []
    for visible_root in visible_roots:
        for path in visible_root.rglob("*"):
            if not path.is_file() or path.suffix not in checked_suffixes:
                continue
            text = path.read_text(encoding="utf-8")
            if han_pattern.search(text):
                offenders.append(str(path))

    assert offenders == []
