"""Skill loader — two-layer injection for cognitive and learned skills.

The loader is now ablation-aware via :class:`CognitiveConfig`:

* ``cognitive/`` skills are skipped when ``use_cognitive_skills`` is False
  (default behaviour also skips them — see ``reload`` for the legacy rule
  that is preserved for backwards compatibility).
* Learned skills whose ``phase`` falls outside ``enabled_organs`` are
  hidden from both the system-prompt description list and the on-demand
  ``load_skill`` tool, so the agent literally cannot reach them.

When no config is supplied the loader matches the original behaviour
exactly: only ``cognitive/`` is skipped, every other skill is visible.
"""
from __future__ import annotations

import re
from pathlib import Path

from agent.cognitive_config import CognitiveConfig, MODE_PARTIAL_SWDV, SWDV_ORGANS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _normalize_organ(value: str | None) -> str:
    """Map a phase/skill label to a canonical SWDV organ id.

    Handles the ``world-model`` (hyphen) vs ``world_model`` (underscore)
    mismatch between the cognitive skill folder/phase tag and the
    canonical organ ids in :data:`SWDV_ORGANS`.
    """
    if not value:
        return ""
    return str(value).strip().lower().replace("-", "_")


class SkillLoader:
    """Two-layer skill injection.

    Layer 1 (cheap): skill name + description in system prompt.
    Layer 2 (on demand): full skill body returned as tool result.
    """

    def __init__(
        self,
        skills_dir: Path | None = None,
        cognitive_config: CognitiveConfig | None = None,
    ):
        self.skills_dir = skills_dir or (PROJECT_ROOT / "skills")
        self.cognitive_config = cognitive_config or CognitiveConfig.default()
        # ``self.skills`` always contains *all* skills present on disk that
        # the legacy loader would have surfaced; ablation filtering is
        # applied lazily so changing config doesn't require a re-scan.
        self.skills: dict[str, dict] = {}
        self.reload()

    def set_cognitive_config(self, config: CognitiveConfig) -> None:
        """Swap the config without re-scanning the disk."""
        self.cognitive_config = config or CognitiveConfig.default()

    def reload(self):
        """(Re)scan the skills directory tree."""
        self.skills.clear()
        if not self.skills_dir.exists():
            return
        for f in sorted(self.skills_dir.rglob("*.md")):
            rel = f.relative_to(self.skills_dir)
            if rel.parts and rel.parts[0] == "cognitive":
                # Legacy behaviour: cognitive skills are not auto-loaded
                # even in default mode (see soul.md for the canonical SWDV
                # cognitive prompt).  Ablation toggles refine this further
                # via ``_visible_items``.
                if not self.cognitive_config.use_cognitive_skills:
                    continue
            text = f.read_text()
            meta, body = self._parse_frontmatter(text)
            name = meta.get("name") or self._default_skill_name(rel)
            if name in self.skills:
                name = self._dedupe_name(name, rel)
            layer = rel.parts[0] if rel.parts else "learned"
            self.skills[name] = {
                "meta": meta,
                "body": body,
                "path": str(f),
                "layer": layer,
            }

    @staticmethod
    def _default_skill_name(rel: Path) -> str:
        """Derive a stable skill name for markdown files without frontmatter."""
        if rel.name == "SKILL.md" and len(rel.parts) >= 2:
            return rel.parent.name
        stem = rel.stem
        if stem.upper() == "SKILL" and rel.parent.name:
            return rel.parent.name
        return stem

    def _dedupe_name(self, name: str, rel: Path) -> str:
        suffix = "-".join(part.removesuffix(".md") for part in rel.parts)
        candidate = f"{name}@{suffix}"
        i = 2
        while candidate in self.skills:
            candidate = f"{name}@{suffix}-{i}"
            i += 1
        return candidate

    @staticmethod
    def _parse_frontmatter(text: str) -> tuple[dict, str]:
        match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
        if not match:
            return {}, text
        meta: dict[str, str] = {}
        for line in match.group(1).strip().splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                meta[key.strip()] = val.strip().strip('"').strip("'")
        return meta, match.group(2).strip()

    # -- Visibility filter ----------------------------------------------------

    def _visible_items(self) -> list[tuple[str, dict]]:
        """Return ``(name, skill)`` pairs that the agent may currently see.

        Default behaviour (full SWDV) returns every skill that ``reload``
        loaded.  Ablation modes apply layer + phase filtering here so the
        on-disk inventory remains untouched and re-enabling an organ does
        not require a re-scan.
        """
        cfg = self.cognitive_config
        if cfg.is_default and cfg.use_cognitive_skills:
            return list(self.skills.items())

        out: list[tuple[str, dict]] = []
        for name, skill in self.skills.items():
            layer = skill.get("layer")
            phase = skill.get("meta", {}).get("phase", "")
            if layer == "cognitive":
                if not cfg.use_cognitive_skills:
                    continue
                # Partial-SWDV (component leave-out): hide the cognitive
                # skill file of a *disabled* organ so the ablation removes
                # that organ from every surface (soul paragraph, cognitive
                # skill, reflection schema, evolve phase enum). Without this
                # a ``no_value`` run would still expose ``skills/cognitive/
                # value`` to ``load_skill``, leaking the dropped organ.
                # Default / full-SWDV never reaches here (short-circuited
                # above); no_swdv already drops cognitive skills via
                # ``use_cognitive_skills=False``.
                if cfg.mode == MODE_PARTIAL_SWDV:
                    organ = _normalize_organ(phase) or _normalize_organ(name)
                    if organ in SWDV_ORGANS and organ not in cfg.enabled_organs:
                        continue
                out.append((name, skill))
                continue
            # Learned skills: filter by phase tag when the config gates it.
            if not cfg.allowed_skill_phase(phase):
                continue
            out.append((name, skill))
        return out

    # -- Layer 1 ---------------------------------------------------------------

    def get_descriptions(self) -> str:
        """Short descriptions for the system prompt (~100 tokens / skill)."""
        items = self._visible_items()
        if not items:
            return "(no skills available)"

        cognitive_lines: list[str] = []
        learned_lines: list[str] = []

        for name, skill in items:
            desc = skill["meta"].get("description", "No description")
            phase = skill["meta"].get("phase", "")
            tag = f" [{skill['layer']}, {phase}]" if phase else f" [{skill['layer']}]"
            line = f"    - {name}: {desc}{tag}"
            (cognitive_lines if skill["layer"] == "cognitive" else learned_lines).append(line)

        sections: list[str] = []
        if cognitive_lines:
            sections.append("  Cognitive:\n" + "\n".join(cognitive_lines))
        if learned_lines:
            sections.append("  Learned:\n" + "\n".join(learned_lines))
        return "\n".join(sections) if sections else "(no skills available)"

    def get_full_context(self, *, layer: str | None = None) -> str:
        """Return full markdown bodies for preloading skills into the prompt."""
        blocks: list[str] = []
        for name, skill in self._visible_items():
            if layer is not None and skill["layer"] != layer:
                continue
            blocks.append(f'<skill name="{name}" layer="{skill["layer"]}">\n{skill["body"]}\n</skill>')
        return "\n\n".join(blocks) if blocks else "(no skills preloaded)"

    # -- Layer 2 ---------------------------------------------------------------

    def get_content(self, name: str) -> str:
        """Full skill body, returned in tool_result."""
        visible = dict(self._visible_items())
        skill = visible.get(name)
        if not skill:
            avail = ", ".join(visible.keys())
            return f"Error: Unknown skill '{name}'. Available: {avail}"
        return f'<skill name="{name}">\n{skill["body"]}\n</skill>'

    # -- Inventory accessors (used by EvolveEngine) ---------------------------

    def visible_skills(self) -> dict[str, dict]:
        """Public accessor: dict view of currently-visible skills."""
        return dict(self._visible_items())
