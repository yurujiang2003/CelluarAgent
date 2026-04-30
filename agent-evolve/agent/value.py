"""Value module: post-episode reflection schema and normalization.

This module treats Value as an "attribution + evidence compressor", not a
runtime scorer. It converts loosely structured model output into a stable,
evolution-ready reflection object.

Two normalisation paths are exposed:

* :func:`normalize_reflection` — produces the SWDV reflection schema.
  Given the default ``enabled_organs=None`` (or the canonical four
  organs), the function is byte-identical with the pre-ablation
  framework so existing experiments are unaffected.  Restricting
  ``enabled_organs`` collapses ``swdv_attribution`` to the chosen organs
  and clamps ``capability_gap.phase`` / ``counterfactual.target_phase``
  into the same set.
* :func:`normalize_generic_reflection` — produces the no-SWDV schema
  used by the *no_swdv* ablation: replaces ``capability_gap`` /
  ``counterfactual`` / ``swdv_attribution`` with ``failure_analysis`` /
  ``improvement_hypothesis``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from agent.cognitive_config import SWDV_ORGANS


_PHASES = {"sense", "world_model", "decide", "value"}
_PHASE_STATUS = {"strong", "partial", "weak", "uncertain"}
_GAP_TYPES = {"missing_skill", "misapplied_skill", "insufficient_observation", "uncertain"}
_OUTCOME_SOURCES = {"benchmark", "verifier", "execution", "user_feedback", "self_assessed"}
_SKILL_SCORE_LEVELS = {
    0: "0-blocking",
    2: "2-harmful",
    4: "4-weak",
    6: "6-moderate",
    8: "8-strong",
    10: "10-critical",
}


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


def _coerce_skill_score(value: Any) -> int:
    try:
        v = int(float(value))
    except (TypeError, ValueError):
        return 4
    # snap to nearest bucket in {0,2,4,6,8,10}
    buckets = [0, 2, 4, 6, 8, 10]
    return min(buckets, key=lambda b: abs(b - v))


def _normalize_skill_ratings(raw: Any, skills_loaded: list[str]) -> list[dict]:
    ratings: list[dict] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            score = _coerce_skill_score(item.get("score", 4))
            level = str(item.get("level", _SKILL_SCORE_LEVELS[score])).strip()
            ratings.append(
                {
                    "name": name,
                    "score": score,
                    "level": level if level else _SKILL_SCORE_LEVELS[score],
                    "evidence": _to_list(item.get("evidence")),
                    "reasoning": str(item.get("reasoning", "")).strip(),
                }
            )

    # Backfill missing loaded skills with neutral rating.
    existing = {r["name"] for r in ratings}
    for skill in skills_loaded:
        if skill and skill not in existing:
            ratings.append(
                {
                    "name": skill,
                    "score": 4,
                    "level": _SKILL_SCORE_LEVELS[4],
                    "evidence": [],
                    "reasoning": "",
                }
            )
    return ratings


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


def _resolve_enabled_organs(enabled_organs: Iterable[str] | None) -> tuple[str, ...]:
    """Return the canonical SWDV organ tuple given an optional override.

    ``None`` (the default) is treated as the full canonical set so the
    original normalisation output is preserved bit-for-bit.
    """
    if enabled_organs is None:
        return SWDV_ORGANS
    organs = tuple(o for o in SWDV_ORGANS if o in {str(x).strip().lower() for x in enabled_organs})
    return organs or SWDV_ORGANS


def normalize_reflection(
    raw: dict,
    *,
    trace_skills_loaded: list[str] | None = None,
    enabled_organs: Iterable[str] | None = None,
) -> dict:
    """Normalize reflection into a stable evolution-ready schema.

    Parameters
    ----------
    raw:
        The (loosely structured) reflection emitted by the model.
    trace_skills_loaded:
        Skills the agent actually loaded during the episode.
    enabled_organs:
        Optional subset of SWDV organs.  When ``None`` (the default) the
        function preserves its original behaviour exactly.  When a strict
        subset is supplied (used by the partial-SWDV ablation), the
        normalised ``swdv_attribution`` only contains the listed organs
        and ``capability_gap.phase`` / ``counterfactual.target_phase``
        are clamped into the same set.
    """
    organs = _resolve_enabled_organs(enabled_organs)
    use_full_organs = enabled_organs is None or set(organs) == _PHASES
    fallback_phase = organs[0] if organs else "value"

    data = raw if isinstance(raw, dict) else {}
    trace_skills_loaded = trace_skills_loaded or []

    outcome_raw = data.get("outcome")
    if isinstance(outcome_raw, dict):
        outcome_success = bool(outcome_raw.get("success", False))
        outcome_score = _clip01(outcome_raw.get("score"), default=1.0 if outcome_success else 0.0)
        outcome_source = str(outcome_raw.get("source", "self_assessed")).strip().lower()
        outcome_evidence = _to_list(outcome_raw.get("evidence"))
    else:
        outcome_score = _clip01(outcome_raw, default=0.0)
        outcome_success = outcome_score >= 0.5
        outcome_source = str(data.get("outcome_source", "self_assessed")).strip().lower()
        outcome_evidence = _to_list(data.get("evidence"))

    if outcome_source not in _OUTCOME_SOURCES:
        outcome_source = "self_assessed"

    swdv_raw = data.get("swdv_attribution", {})
    if not isinstance(swdv_raw, dict):
        swdv_raw = {}
    swdv = {
        phase: PhaseAttribution.from_raw(swdv_raw.get(phase)).to_dict()
        for phase in organs
    }

    skills_loaded = _to_list(data.get("skills_loaded")) or list(trace_skills_loaded)

    helpful = _to_list(data.get("skills_helpful"))
    unhelpful = _to_list(data.get("skills_unhelpful"))
    misused = _to_list(data.get("skill_misused"))
    skill_effects_raw = data.get("skill_effects", {})
    if not isinstance(skill_effects_raw, dict):
        skill_effects_raw = {}

    ratings = _normalize_skill_ratings(skill_effects_raw.get("ratings"), skills_loaded)

    if not ratings and (helpful or unhelpful or misused):
        for name in skills_loaded:
            if name in misused:
                score = 2
            elif name in helpful:
                score = 8
            elif name in unhelpful:
                score = 4
            else:
                score = 4
            ratings.append(
                {
                    "name": name,
                    "score": score,
                    "level": _SKILL_SCORE_LEVELS[score],
                    "evidence": [],
                    "reasoning": "",
                }
            )

    derived_helpful = [r["name"] for r in ratings if r["score"] >= 6]
    derived_unhelpful = [r["name"] for r in ratings if r["score"] <= 4]
    derived_misused = [r["name"] for r in ratings if r["score"] <= 2]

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

    # Default behaviour: clamp to canonical _PHASES with "value" fallback.
    # Ablation mode: clamp to enabled organs with first-organ fallback.
    valid_phase_set = _PHASES if use_full_organs else set(organs)
    valid_phase_default = "value" if use_full_organs else fallback_phase
    if gap_phase not in valid_phase_set:
        gap_phase = valid_phase_default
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
    if counterfactual["target_phase"] not in valid_phase_set:
        counterfactual["target_phase"] = valid_phase_default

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
            "ratings": ratings,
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

    normalized["skills_helpful"] = derived_helpful
    normalized["skills_unhelpful"] = derived_unhelpful
    normalized["skill_misused"] = derived_misused
    return normalized


def normalize_generic_reflection(
    raw: dict,
    *,
    trace_skills_loaded: list[str] | None = None,
) -> dict:
    """Normalize reflection for the no-SWDV ablation.

    The schema replaces ``capability_gap`` / ``counterfactual`` /
    ``swdv_attribution`` with a flat ``failure_analysis`` and
    ``improvement_hypothesis`` pair.  Helper aliases (``skills_helpful``
    etc.) are preserved so any downstream tooling that still inspects
    them keeps working.
    """
    data = raw if isinstance(raw, dict) else {}
    trace_skills_loaded = trace_skills_loaded or []

    outcome_raw = data.get("outcome")
    if isinstance(outcome_raw, dict):
        outcome_success = bool(outcome_raw.get("success", False))
        outcome_score = _clip01(outcome_raw.get("score"), default=1.0 if outcome_success else 0.0)
        outcome_source = str(outcome_raw.get("source", "self_assessed")).strip().lower()
        outcome_evidence = _to_list(outcome_raw.get("evidence"))
    else:
        outcome_score = _clip01(outcome_raw, default=0.0)
        outcome_success = outcome_score >= 0.5
        outcome_source = str(data.get("outcome_source", "self_assessed")).strip().lower()
        outcome_evidence = _to_list(data.get("evidence"))
    if outcome_source not in _OUTCOME_SOURCES:
        outcome_source = "self_assessed"

    skills_loaded = _to_list(data.get("skills_loaded")) or list(trace_skills_loaded)
    skill_effects_raw = data.get("skill_effects", {})
    if not isinstance(skill_effects_raw, dict):
        skill_effects_raw = {}
    ratings = _normalize_skill_ratings(skill_effects_raw.get("ratings"), skills_loaded)

    derived_helpful = [r["name"] for r in ratings if r["score"] >= 6]
    derived_unhelpful = [r["name"] for r in ratings if r["score"] <= 4]
    derived_misused = [r["name"] for r in ratings if r["score"] <= 2]

    failure_raw = data.get("failure_analysis", {})
    if not isinstance(failure_raw, dict):
        failure_raw = {"description": str(failure_raw or "").strip()}
    failure_analysis = {
        "description": str(failure_raw.get("description", "")).strip(),
        "evidence": _to_list(failure_raw.get("evidence")),
        "reasoning": str(failure_raw.get("reasoning", "")).strip(),
    }

    improvement_raw = data.get("improvement_hypothesis", {})
    if not isinstance(improvement_raw, dict):
        improvement_raw = {}
    improvement_hypothesis = {
        "proposed_behavior_change": str(improvement_raw.get("proposed_behavior_change", "")).strip(),
        "expected_effect": str(improvement_raw.get("expected_effect", "")).strip(),
        "confidence": _clip01(improvement_raw.get("confidence"), default=0.0),
        "reasoning": str(improvement_raw.get("reasoning", "")).strip(),
    }

    uncertainty = _normalize_uncertainty(data.get("uncertainty"))
    reflection_quality_raw = data.get("reflection_quality", {})
    if isinstance(reflection_quality_raw, dict):
        reflection_quality = {
            "evidence_coverage": _clip01(reflection_quality_raw.get("evidence_coverage"), default=0.0),
            "likely_overreach": bool(reflection_quality_raw.get("likely_overreach", False)),
            "reasoning": str(reflection_quality_raw.get("reasoning", "")).strip(),
        }
    else:
        reflection_quality = {
            "evidence_coverage": 0.0,
            "likely_overreach": False,
            "reasoning": "",
        }

    return {
        "outcome": {
            "success": outcome_success,
            "score": outcome_score,
            "source": outcome_source,
            "evidence": outcome_evidence,
        },
        "skills_loaded": skills_loaded,
        "skill_effects": {
            "ratings": ratings,
            "reasoning": str(skill_effects_raw.get("reasoning", "")).strip(),
        },
        "failure_analysis": failure_analysis,
        "improvement_hypothesis": improvement_hypothesis,
        "uncertainty": uncertainty,
        "reflection_quality": reflection_quality,
        "skills_helpful": derived_helpful,
        "skills_unhelpful": derived_unhelpful,
        "skill_misused": derived_misused,
    }
