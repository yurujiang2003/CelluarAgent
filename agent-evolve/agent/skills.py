"""Skill loader — two-layer injection for cognitive and learned skills."""
from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SkillLoader:
    """Two-layer skill injection.

    Layer 1 (cheap): skill name + description in system prompt.
    Layer 2 (on demand): full skill body returned as tool result.
    """

    def __init__(self, skills_dir: Path | None = None):
        self.skills_dir = skills_dir or (PROJECT_ROOT / "skills")
        self.skills: dict[str, dict] = {}
        self.reload()

    def reload(self):
        """(Re)scan the skills directory tree."""
        self.skills.clear()
        if not self.skills_dir.exists():
            return
        for f in sorted(self.skills_dir.rglob("*.md")):
            rel = f.relative_to(self.skills_dir)
            if rel.parts and rel.parts[0] == "cognitive":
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

    # -- Layer 1 ---------------------------------------------------------------

    def get_descriptions(self) -> str:
        """Short descriptions for the system prompt (~100 tokens / skill)."""
        if not self.skills:
            return "(no skills available)"

        cognitive_lines: list[str] = []
        learned_lines: list[str] = []

        for name, skill in self.skills.items():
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
        for name, skill in self.skills.items():
            if layer is not None and skill["layer"] != layer:
                continue
            blocks.append(f'<skill name="{name}" layer="{skill["layer"]}">\n{skill["body"]}\n</skill>')
        return "\n\n".join(blocks) if blocks else "(no skills preloaded)"

    # -- Layer 2 ---------------------------------------------------------------

    def get_content(self, name: str) -> str:
        """Full skill body, returned in tool_result."""
        skill = self.skills.get(name)
        if not skill:
            avail = ", ".join(self.skills.keys())
            return f"Error: Unknown skill '{name}'. Available: {avail}"
        return f'<skill name="{name}">\n{skill["body"]}\n</skill>'
