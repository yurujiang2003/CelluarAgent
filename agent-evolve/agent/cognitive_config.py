"""Central configuration for cognitive ablation experiments.

The default ``CognitiveConfig.default()`` reproduces the original framework
behaviour bit-for-bit (full SWDV, soul-driven cognitive prompt, learned
skills tagged with phases, reflection emits the full SWDV schema).  Other
factory methods enable the two ablation families described in the design
report:

* :meth:`CognitiveConfig.no_swdv` — fully strips the SWDV cognitive layer
  (no soul, no cognitive skills, no SWDV reflection, no skill phase tags).
* :meth:`CognitiveConfig.swdv_partial` — keeps the SWDV scaffolding but
  restricts which "organs" are exposed at runtime, in reflection, and in
  evolve proposals.

This file is the single source of truth for all downstream consumers
(``SkillLoader``, ``AgentLoop``, ``value`` / ``value_prompts``,
``EvolveEngine``).  Keep it free of heavy imports so it can be safely
referenced from worker subprocesses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

# Canonical organ ordering — used wherever we need a deterministic listing
# (system prompt, reflection schema, evolve proposal enum).
SWDV_ORGANS: tuple[str, ...] = ("sense", "world_model", "decide", "value")

# Modes recognised by ``CognitiveConfig.mode``.  Stored as plain strings so
# experiment recorders / log parsers don't need to import this module.
MODE_FULL_SWDV = "swdv"
MODE_PARTIAL_SWDV = "swdv_partial"
MODE_NO_SWDV = "no_swdv"
ALLOWED_MODES = (MODE_FULL_SWDV, MODE_PARTIAL_SWDV, MODE_NO_SWDV)


def _normalize_organs(organs: Iterable[str] | None) -> tuple[str, ...]:
    """Return organs intersected with ``SWDV_ORGANS`` in canonical order."""
    if not organs:
        return ()
    seen = {str(o).strip().lower() for o in organs if str(o).strip()}
    return tuple(o for o in SWDV_ORGANS if o in seen)


@dataclass(frozen=True)
class CognitiveConfig:
    """Runtime + reflection + evolve switches for ablation experiments.

    Default construction (or :meth:`default`) reproduces the original
    framework: every layer is on and every SWDV organ is enabled.
    """

    mode: str = MODE_FULL_SWDV
    enabled_organs: tuple[str, ...] = SWDV_ORGANS

    # Agent-side switches.
    use_soul: bool = True
    use_cognitive_skills: bool = True

    # Reflection-side switches.
    use_swdv_reflection: bool = True
    use_skill_phase_tags: bool = True

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> "CognitiveConfig":
        """Original framework — keep this method semantically frozen."""
        return cls()

    @classmethod
    def no_swdv(cls) -> "CognitiveConfig":
        """Ablation 1: fully strip the SWDV cognitive layer."""
        return cls(
            mode=MODE_NO_SWDV,
            enabled_organs=(),
            use_soul=False,
            use_cognitive_skills=False,
            use_swdv_reflection=False,
            use_skill_phase_tags=False,
        )

    @classmethod
    def swdv_partial(cls, enabled_organs: Iterable[str]) -> "CognitiveConfig":
        """Ablation 2: keep SWDV scaffolding but restrict enabled organs."""
        organs = _normalize_organs(enabled_organs)
        if not organs:
            # Empty enabled organ list is meaningless under partial SWDV;
            # callers that want zero organs should use ``no_swdv()`` instead.
            raise ValueError(
                "swdv_partial requires at least one organ from "
                f"{SWDV_ORGANS}; got an empty selection."
            )
        return cls(
            mode=MODE_PARTIAL_SWDV,
            enabled_organs=organs,
            use_soul=True,
            use_cognitive_skills=True,
            use_swdv_reflection=True,
            use_skill_phase_tags=True,
        )

    # ------------------------------------------------------------------
    # Derived predicates / helpers
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        if self.mode not in ALLOWED_MODES:
            raise ValueError(
                f"Unknown cognitive mode {self.mode!r}; "
                f"expected one of {ALLOWED_MODES}."
            )
        organs = _normalize_organs(self.enabled_organs)
        if self.mode == MODE_FULL_SWDV:
            # Full mode must enable every organ — otherwise the user really
            # wanted partial mode.  Re-coerce silently for ergonomics.
            organs = SWDV_ORGANS
        elif self.mode == MODE_NO_SWDV:
            organs = ()
        # Frozen dataclass: write via ``object.__setattr__``.
        object.__setattr__(self, "enabled_organs", organs)

    @property
    def is_default(self) -> bool:
        """True iff this config matches ``CognitiveConfig.default()``."""
        return self == CognitiveConfig()

    @property
    def applies_skill_filtering(self) -> bool:
        """Whether any skill-visibility filter must be applied at all."""
        # In full mode every skill is visible (cognitive layer is still
        # filtered out by the loader's own legacy rule, see SkillLoader).
        return self.mode != MODE_FULL_SWDV or not self.use_cognitive_skills

    def is_organ_enabled(self, organ: str) -> bool:
        return organ in self.enabled_organs

    def allowed_skill_phase(self, phase: str | None) -> bool:
        """Whether a learned skill with the given phase tag is permitted."""
        if not self.use_skill_phase_tags:
            # Phase tags are meaningless in this config — ignore them.
            return True
        if not phase:
            # Untagged learned skill is always allowed; phase tags are an
            # optional credit-assignment hint, not an access gate.
            return True
        organ = phase.strip().lower()
        if organ not in SWDV_ORGANS:
            # Unknown phases are passed through so we never silently hide
            # legacy / hand-authored skills.
            return True
        return organ in self.enabled_organs

    # ------------------------------------------------------------------
    # Serialisation (for experiment recorder / monitor logs)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "enabled_organs": list(self.enabled_organs),
            "use_soul": self.use_soul,
            "use_cognitive_skills": self.use_cognitive_skills,
            "use_swdv_reflection": self.use_swdv_reflection,
            "use_skill_phase_tags": self.use_skill_phase_tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CognitiveConfig":
        if not data:
            return cls.default()
        mode = str(data.get("mode", MODE_FULL_SWDV)).strip().lower()
        organs = data.get("enabled_organs")
        if mode == MODE_NO_SWDV:
            return cls.no_swdv()
        if mode == MODE_PARTIAL_SWDV:
            return cls.swdv_partial(organs or SWDV_ORGANS)
        return cls.default()


__all__ = [
    "CognitiveConfig",
    "SWDV_ORGANS",
    "MODE_FULL_SWDV",
    "MODE_PARTIAL_SWDV",
    "MODE_NO_SWDV",
    "ALLOWED_MODES",
]
