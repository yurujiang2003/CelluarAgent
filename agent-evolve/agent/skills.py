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
        for f in sorted(self.skills_dir.rglob("SKILL.md")):
            text = f.read_text()
            meta, body = self._parse_frontmatter(text)
            name = meta.get("name", f.parent.name)
            rel = f.relative_to(self.skills_dir)
            layer = rel.parts[0] if rel.parts else "learned"
            self.skills[name] = {
                "meta": meta,
                "body": body,
                "path": str(f),
                "layer": layer,
            }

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

    # -- Layer 2 ---------------------------------------------------------------

    def get_content(self, name: str) -> str:
        """Full skill body, returned in tool_result."""
        skill = self.skills.get(name)
        if not skill:
            avail = ", ".join(self.skills.keys())
            return f"Error: Unknown skill '{name}'. Available: {avail}"
        return f'<skill name="{name}">\n{skill["body"]}\n</skill>'
