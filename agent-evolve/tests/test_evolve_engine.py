#!/usr/bin/env python3
"""Regression tests for ``EvolveEngine.apply``/``revert`` path resolution.

Historically ``apply(action="modify")`` rebuilt the on-disk path from the
proposal's top-level ``skill_name`` (``learned/<name>/SKILL.md``), which
broke whenever the LLM emitted a ``skill_name`` that disagreed with the
frontmatter ``name:`` in the embedded SKILL.md content. The loader
re-keys skills by the frontmatter name after reload, so on the NEXT
cycle the proposer saw the (frontmatter) name in the inventory, emitted
``{"action":"modify","skill_name":"<frontmatter-name>"}``, and ``apply``
dutifully failed with ``Skill '<name>' not found for modification.`` —
even though the skill very much existed on disk.

These tests pin the fix: resolve the SKILL.md path via the loader's
registered entry before falling back to the naive guess, and propagate
the resolved path through the backup so ``revert`` restores to the same
file rather than creating a phantom directory under the mismatched name.

Tests intentionally avoid touching the real LLM provider by patching
``get_llm_provider`` with a stub — ``apply``/``revert`` never call the
model, but ``EvolveEngine.__init__`` does.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("MODEL_ID", "mock-model")
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _StubProvider:
    """No-op LLM provider — apply/revert never call it."""

    name = "stub"

    def chat_completions_create(self, params):  # pragma: no cover — safety net
        raise AssertionError("apply/revert must not hit the LLM provider")


def _build_engine(tmp_path: Path):
    """Build an EvolveEngine rooted at ``tmp_path`` with a real SkillLoader."""
    from agent.skills import SkillLoader
    from evolve.engine import EvolveEngine

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    (skills_dir / "learned").mkdir(exist_ok=True)

    loader = SkillLoader(skills_dir=skills_dir)

    reflection_dir = tmp_path / "evolve" / "reflections"
    reflection_dir.mkdir(parents=True, exist_ok=True)
    evolution_log = tmp_path / "evolve" / "evolution_log.md"

    with patch("evolve.engine.get_llm_provider", return_value=_StubProvider()):
        engine = EvolveEngine(
            skill_loader=loader,
            reflection_dir=reflection_dir,
            evolution_log=evolution_log,
            k=5,
        )
    return engine, skills_dir


def _write_skill(
    skills_dir: Path,
    *,
    dir_name: str,
    frontmatter_name: str,
    body: str = "Initial body",
) -> Path:
    """Create a SKILL.md where the directory name and frontmatter name differ.

    Mirrors the Qwen failure mode: the directory was named with one
    spelling (underscore) but the frontmatter ``name:`` uses another
    (hyphen).
    """
    skill_dir = skills_dir / "learned" / dir_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    md = skill_dir / "SKILL.md"
    md.write_text(
        "---\n"
        f"name: {frontmatter_name}\n"
        "description: test skill\n"
        "phase: decide\n"
        "---\n"
        f"{body}\n"
    )
    return md


# ---------------------------------------------------------------------------
# Regression: the Qwen case
# ---------------------------------------------------------------------------


def test_apply_modify_finds_skill_when_dir_name_differs_from_frontmatter(tmp_path):
    """Underscore dir + hyphen frontmatter used to break modify. Must not now."""
    engine, skills_dir = _build_engine(tmp_path)
    md_path = _write_skill(
        skills_dir,
        dir_name="enforce_word_count_increment",  # original create-time spelling
        frontmatter_name="enforce-word-count-increment",  # loader-visible name
        body="Old body.",
    )
    engine.loader.reload()
    assert "enforce-word-count-increment" in engine.loader.skills, (
        "precondition: loader keys by frontmatter name"
    )

    proposal = {
        "action": "modify",
        "skill_name": "enforce-word-count-increment",  # matches inventory
        "phase": "decide",
        "reason": "improve",
        "content": (
            "---\n"
            "name: enforce-word-count-increment\n"
            "description: updated\n"
            "phase: decide\n"
            "---\n"
            "New body.\n"
        ),
    }
    backup = engine.apply(proposal)
    assert backup is not None, "apply must succeed via loader lookup"
    assert backup["skill_md_path"] == str(md_path), (
        "backup must record the actual resolved path, not the naive guess"
    )
    assert md_path.read_text().endswith("New body.\n")
    # The naive-guess directory must NOT have been created.
    assert not (skills_dir / "learned" / "enforce-word-count-increment").exists()


def test_revert_modify_restores_into_original_dir(tmp_path):
    """revert must restore ``old_content`` to the same file apply rewrote."""
    engine, skills_dir = _build_engine(tmp_path)
    md_path = _write_skill(
        skills_dir,
        dir_name="enforce_word_count_increment",
        frontmatter_name="enforce-word-count-increment",
        body="Original body.",
    )
    engine.loader.reload()

    proposal = {
        "action": "modify",
        "skill_name": "enforce-word-count-increment",
        "phase": "decide",
        "reason": "r",
        "content": "---\nname: enforce-word-count-increment\ndescription: new\nphase: decide\n---\nChanged.\n",
    }
    backup = engine.apply(proposal)
    assert backup is not None
    assert md_path.read_text().endswith("Changed.\n")

    engine.revert(proposal, backup)

    # The original file (in the underscore dir) must contain the old body.
    assert md_path.exists()
    assert md_path.read_text().endswith("Original body.\n")
    # No phantom hyphen-named dir should have sprouted during revert.
    assert not (skills_dir / "learned" / "enforce-word-count-increment").exists()


def test_apply_delete_removes_actual_dir_not_guess(tmp_path):
    """delete + mismatched name must remove the real directory."""
    engine, skills_dir = _build_engine(tmp_path)
    md_path = _write_skill(
        skills_dir,
        dir_name="enforce_word_count_increment",
        frontmatter_name="enforce-word-count-increment",
    )
    engine.loader.reload()

    proposal = {
        "action": "delete",
        "skill_name": "enforce-word-count-increment",
        "phase": "decide",
        "reason": "r",
        "content": "",
    }
    backup = engine.apply(proposal)
    assert backup is not None
    assert not md_path.parent.exists(), "actual dir must be gone"
    assert backup["old_content"] is not None


def test_revert_delete_restores_to_original_dir(tmp_path):
    engine, skills_dir = _build_engine(tmp_path)
    md_path = _write_skill(
        skills_dir,
        dir_name="enforce_word_count_increment",
        frontmatter_name="enforce-word-count-increment",
        body="Was here.",
    )
    engine.loader.reload()

    proposal = {
        "action": "delete",
        "skill_name": "enforce-word-count-increment",
        "phase": "decide",
        "reason": "r",
        "content": "",
    }
    backup = engine.apply(proposal)
    assert backup is not None
    engine.revert(proposal, backup)
    assert md_path.exists()
    assert md_path.read_text().endswith("Was here.\n")


# ---------------------------------------------------------------------------
# Sanity: non-mismatched cases still work
# ---------------------------------------------------------------------------


def test_apply_modify_works_when_dir_and_name_match(tmp_path):
    engine, skills_dir = _build_engine(tmp_path)
    md_path = _write_skill(
        skills_dir,
        dir_name="simple-skill",
        frontmatter_name="simple-skill",
        body="v1",
    )
    engine.loader.reload()

    proposal = {
        "action": "modify",
        "skill_name": "simple-skill",
        "phase": "decide",
        "reason": "r",
        "content": "---\nname: simple-skill\ndescription: d\nphase: decide\n---\nv2\n",
    }
    backup = engine.apply(proposal)
    assert backup is not None
    assert backup["skill_md_path"] == str(md_path)
    assert md_path.read_text().endswith("v2\n")


def test_apply_modify_missing_skill_returns_none(tmp_path):
    engine, _ = _build_engine(tmp_path)
    proposal = {
        "action": "modify",
        "skill_name": "does-not-exist",
        "phase": "decide",
        "reason": "r",
        "content": "---\nname: does-not-exist\ndescription: d\nphase: decide\n---\nx\n",
    }
    assert engine.apply(proposal) is None


def test_apply_create_records_path_in_backup(tmp_path):
    """create keeps the legacy directory-from-skill_name behaviour, but
    now also records the resolved path so revert can undo it."""
    engine, skills_dir = _build_engine(tmp_path)
    proposal = {
        "action": "create",
        "skill_name": "new-skill",
        "phase": "decide",
        "reason": "r",
        "content": "---\nname: new-skill\ndescription: d\nphase: decide\n---\nbody\n",
    }
    backup = engine.apply(proposal)
    assert backup is not None
    expected = skills_dir / "learned" / "new-skill" / "SKILL.md"
    assert backup["skill_md_path"] == str(expected)
    assert expected.exists()

    engine.revert(proposal, backup)
    assert not expected.parent.exists(), "revert create must delete the dir"


# ---------------------------------------------------------------------------
# Back-compat: revert on a pre-fix backup without skill_md_path
# ---------------------------------------------------------------------------


def test_revert_falls_back_to_legacy_guess_when_no_path_recorded(tmp_path):
    """Older backups (written before this fix) omit ``skill_md_path``.

    ``revert`` must still work for the common matched-name case by
    falling back to the legacy ``learned/<skill_name>/SKILL.md`` guess.
    """
    engine, skills_dir = _build_engine(tmp_path)
    md_path = _write_skill(
        skills_dir,
        dir_name="legacy-skill",
        frontmatter_name="legacy-skill",
        body="current-body",
    )
    engine.loader.reload()

    # Simulate an in-flight legacy backup (no skill_md_path).
    legacy_backup = {
        "action": "modify",
        "skill_name": "legacy-skill",
        "old_content": "---\nname: legacy-skill\ndescription: d\nphase: decide\n---\noriginal-body\n",
    }
    # Pretend apply already happened — mutate the file to a newer body.
    md_path.write_text("---\nname: legacy-skill\ndescription: d\nphase: decide\n---\nnew-body\n")

    engine.revert({"action": "modify", "skill_name": "legacy-skill"}, legacy_backup)

    assert md_path.read_text().endswith("original-body\n")
