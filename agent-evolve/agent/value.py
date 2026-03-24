"""Value module: post-episode reflection schema and normalization.

This module treats Value as an "attribution + evidence compressor", not a
runtime scorer. It converts loosely structured model output into a stable,
evolution-ready reflection object.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


_PHASES = {"sense", "world_model", "decide", "value"}
_PHASE_STATUS = {"strong", "partial", "weak", "uncertain"}
_GAP_TYPES = {"missing_skill", "misapplied_skill", "insufficient_observation", "uncertain"}
_OUTCOME_SOURCES = {"benchmark", "verifier", "execution", "user_feedback", "self_assessed"}


def _to_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str):
        v = value.strip()
        return [v] if v else []
    return [str(value)]


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip01(value: Any, default: float = 0.0) -> float:
    x = _to_float(value, default=default)
    return max(0.0, min(1.0, x))


def _normalize_uncertainty(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    out: list[dict[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                out.append({
                    "item": str(item.get("item", "")).strip(),
                    "reasoning": str(item.get("reasoning", "")).strip(),
                })
            else:
                text = str(item).strip()
                if text:
                    out.append({"item": text, "reasoning": ""})
        return out
    text = str(raw).strip()
    return [{"item": text, "reasoning": ""}] if text else []


@dataclass
class PhaseAttribution:
    status: str = "uncertain"
    evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    reasoning: str = ""

    @classmethod
    def from_raw(cls, raw: Any) -> "PhaseAttribution":
        if isinstance(raw, dict):
            status = str(raw.get("status", "uncertain")).strip().lower()
            if status not in _PHASE_STATUS:
                status = "uncertain"
            return cls(
                status=status,
                evidence=_to_list(raw.get("evidence")),
                confidence=_clip01(raw.get("confidence"), default=0.0),
                reasoning=str(raw.get("reasoning", "")).strip(),
            )

        # Backward compatibility: older schema used free-text strings.
        text = str(raw).strip() if raw is not None else ""
        status = "uncertain"
        if text:
            status = "partial"
        return cls(status=status, evidence=[text] if text else [], confidence=0.0, reasoning=text)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "evidence": self.evidence,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
        }


def normalize_reflection(raw: dict, *, trace_skills_loaded: list[str] | None = None) -> dict:
    """Normalize reflection into a stable evolution-ready schema."""
    data = raw if isinstance(raw, dict) else {}
    trace_skills_loaded = trace_skills_loaded or []

    # Outcome layer
    outcome_raw = data.get("outcome")
    if isinstance(outcome_raw, dict):
        outcome_success = bool(outcome_raw.get("success", False))
        outcome_score = _clip01(outcome_raw.get("score"), default=1.0 if outcome_success else 0.0)
        outcome_source = str(outcome_raw.get("source", "self_assessed")).strip().lower()
        outcome_evidence = _to_list(outcome_raw.get("evidence"))
    else:
        # Backward compatibility: old schema had scalar outcome + outcome_source.
        outcome_score = _clip01(outcome_raw, default=0.0)
        outcome_success = outcome_score >= 0.5
        outcome_source = str(data.get("outcome_source", "self_assessed")).strip().lower()
        outcome_evidence = _to_list(data.get("evidence"))

    if outcome_source not in _OUTCOME_SOURCES:
        outcome_source = "self_assessed"

    # SWDV attribution layer
    swdv_raw = data.get("swdv_attribution", {})
    if not isinstance(swdv_raw, dict):
        swdv_raw = {}
    swdv = {
        phase: PhaseAttribution.from_raw(swdv_raw.get(phase)).to_dict()
        for phase in _PHASES
    }

    # Skill effects layer
    skills_loaded = _to_list(data.get("skills_loaded")) or list(trace_skills_loaded)

    helpful = _to_list(data.get("skills_helpful"))
    unhelpful = _to_list(data.get("skills_unhelpful"))
    misused = _to_list(data.get("skill_misused"))
    if not misused:
        # Backward compatibility with nested object format.
        skill_effects_raw = data.get("skill_effects", {})
        if isinstance(skill_effects_raw, dict):
            helpful = helpful or _to_list(skill_effects_raw.get("helpful"))
            unhelpful = unhelpful or _to_list(skill_effects_raw.get("unhelpful"))
            misused = _to_list(skill_effects_raw.get("misused"))

    # Capability gap layer
    gap_raw = data.get("capability_gap")
    if isinstance(gap_raw, dict):
        gap_description = str(gap_raw.get("description", "")).strip()
        gap_phase = str(gap_raw.get("phase", "value")).strip().lower()
        gap_type = str(gap_raw.get("gap_type", "uncertain")).strip().lower()
        recurring = bool(gap_raw.get("recurring_suspected", False))
        gap_conf = _clip01(gap_raw.get("confidence"), default=0.0)
        gap_evidence = _to_list(gap_raw.get("evidence"))
        gap_reasoning = str(gap_raw.get("reasoning", "")).strip()
    else:
        gap_description = str(gap_raw).strip() if gap_raw is not None else ""
        gap_phase = str(data.get("capability_gap_phase", "value")).strip().lower()
        gap_type = str(data.get("gap_type", "uncertain")).strip().lower()
        recurring = bool(data.get("recurring_suspected", False))
        gap_conf = _clip01(data.get("confidence"), default=0.0)
        gap_evidence = _to_list(data.get("evidence"))
        gap_reasoning = ""

    if gap_phase not in _PHASES:
        gap_phase = "value"
    if gap_type not in _GAP_TYPES:
        gap_type = "uncertain"

    counterfactual_raw = data.get("counterfactual", {})
    if isinstance(counterfactual_raw, dict):
        counterfactual = {
            "minimal_change": str(counterfactual_raw.get("minimal_change", "")).strip(),
            "target_phase": str(counterfactual_raw.get("target_phase", "value")).strip().lower(),
            "expected_effect": str(counterfactual_raw.get("expected_effect", "")).strip(),
            "confidence": _clip01(counterfactual_raw.get("confidence"), default=0.0),
            "reasoning": str(counterfactual_raw.get("reasoning", "")).strip(),
        }
    else:
        counterfactual = {
            "minimal_change": str(counterfactual_raw).strip() if counterfactual_raw is not None else "",
            "target_phase": gap_phase,
            "expected_effect": "",
            "confidence": 0.0,
            "reasoning": "",
        }
    if counterfactual["target_phase"] not in _PHASES:
        counterfactual["target_phase"] = "value"

    uncertainty = _normalize_uncertainty(data.get("uncertainty"))
    reflection_quality_raw = data.get("reflection_quality", {})
    if isinstance(reflection_quality_raw, dict):
        reflection_quality = {
            "evidence_coverage": _clip01(reflection_quality_raw.get("evidence_coverage"), default=0.0),
            "attribution_stability": _clip01(reflection_quality_raw.get("attribution_stability"), default=0.0),
            "likely_overreach": bool(reflection_quality_raw.get("likely_overreach", False)),
            "reasoning": str(reflection_quality_raw.get("reasoning", "")).strip(),
        }
    else:
        reflection_quality = {
            "evidence_coverage": 0.0,
            "attribution_stability": 0.0,
            "likely_overreach": False,
            "reasoning": "",
        }

    normalized = {
        "outcome": {
            "success": outcome_success,
            "score": outcome_score,
            "source": outcome_source,
            "evidence": outcome_evidence,
        },
        "skills_loaded": skills_loaded,
        "skill_effects": {
            "helpful": helpful,
            "unhelpful": unhelpful,
            "misused": misused,
            "reasoning": str(
                data.get("skill_effects", {}).get("reasoning", "")
                if isinstance(data.get("skill_effects"), dict) else ""
            ).strip(),
        },
        "capability_gap": {
            "description": gap_description,
            "phase": gap_phase,
            "gap_type": gap_type,
            "recurring_suspected": recurring,
            "confidence": gap_conf,
            "evidence": gap_evidence,
            "reasoning": gap_reasoning,
        },
        "counterfactual": counterfactual,
        "uncertainty": uncertainty,
        "reflection_quality": reflection_quality,
        "swdv_attribution": swdv,
    }

    # Convenience aliases for backward compatibility with existing evolve flow.
    normalized["skills_helpful"] = normalized["skill_effects"]["helpful"]
    normalized["skills_unhelpful"] = normalized["skill_effects"]["unhelpful"]
    return normalized

