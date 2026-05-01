"""Prompt templates for Value reflection flow.

The module exposes two layers of API:

* The original module-level constants (``REFLECTION_PROMPT``,
  ``VALUE_STEP_ORDER``, ``VALUE_STEP_PROMPTS``).  These are kept for
  backwards compatibility and continue to encode the full SWDV schema.
* :func:`build_reflection_prompt_spec` and :func:`build_step_prompts`
  which return mode-specific prompts driven by a
  :class:`~agent.cognitive_config.CognitiveConfig`.  The default config
  produces output identical to the legacy constants.

Three reflection schemas exist:

* ``swdv``        — full SWDV attribution (default).
* ``swdv_partial`` — SWDV attribution restricted to the enabled organs.
* ``no_swdv``     — generic outcome-driven schema with
  ``failure_analysis`` + ``improvement_hypothesis`` instead of
  ``capability_gap`` + ``counterfactual`` + ``swdv_attribution``.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.cognitive_config import (
    CognitiveConfig,
    MODE_FULL_SWDV,
    MODE_NO_SWDV,
    MODE_PARTIAL_SWDV,
    SWDV_ORGANS,
)

# ---------------------------------------------------------------------------
# Legacy full-SWDV constants (kept verbatim for backwards compatibility).
# ---------------------------------------------------------------------------

REFLECTION_PROMPT = """\
The episode is complete. Enter Value as a post-hoc reflector and attribution module.

You are NOT a runtime scorer and NOT the action decider. Your job is to compress this
episode into evolution-ready structured evidence.

Protocol (strict order):
1) Record outcome using external signals first (benchmark/verifier/tests/user feedback),
   then execution signals, and only then self-assessment.
2) Evaluate skill marginal effects using rating tiers (0/2/4/6/8/10).
3) Diagnose capability gap with explicit gap_type.
4) Provide one minimal counterfactual.
5) Mark uncertainty and reflection_quality.
6) Put SWDV attribution at the end.

Rules:
- Evidence first: every important conclusion should include concrete evidence.
- Objective-first: use relatively objective external/execution signals to justify all indicators.
- Do not overreach: if evidence is weak, use uncertain.
- A single episode should produce candidate conclusions, not hard mutation commands.
- Distinguish "misapplied_skill" from "missing_skill".
- Add `reasoning` under every major item and every SWDV phase.
- Skill rating level guide (must be evidence-grounded):
  - 0-blocking: skill use directly causes failure/regression or prevents task completion.
  - 2-harmful: strong negative side effects, clearly degrades trajectory though not sole blocker.
  - 4-weak: little or no measurable positive effect; mostly neutral or noisy.
  - 6-moderate: noticeable positive effect on at least one key step, but not decisive.
  - 8-strong: major positive contribution across multiple key steps.
  - 10-critical: decisive enabler; without it the successful path is unlikely.

Output ONLY a YAML block in this exact schema:

```yaml
outcome:
  success: <true|false>
  score: <0.0-1.0>
  source: <benchmark|verifier|execution|user_feedback|self_assessed>
  evidence: []

skills_loaded: []

skill_effects:
  ratings:
    - name: ""
      score: <0|2|4|6|8|10>
      level: <0-blocking|2-harmful|4-weak|6-moderate|8-strong|10-critical>
      evidence: []
      reasoning: ""
  reasoning: ""

capability_gap:
  description: ""
  phase: <sense|world_model|decide|value>
  gap_type: <missing_skill|misapplied_skill|insufficient_observation|uncertain>
  recurring_suspected: <true|false>
  confidence: <0.0-1.0>
  evidence: []
  reasoning: ""

counterfactual:
  minimal_change: ""
  target_phase: <sense|world_model|decide|value>
  expected_effect: ""
  confidence: <0.0-1.0>
  reasoning: ""

uncertainty:
  - item: ""
    reasoning: ""

reflection_quality:
  evidence_coverage: <0.0-1.0>
  attribution_stability: <0.0-1.0>
  likely_overreach: <true|false>
  reasoning: ""

swdv_attribution:
  sense:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  world_model:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  decide:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  value:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
```"""

VALUE_STEP_ORDER = [
    "skill_effects",
    "capability_gap",
    "counterfactual",
    "uncertainty",
    "reflection_quality",
    "swdv_attribution",
]

VALUE_STEP_PROMPTS = {
    "skill_effects": """Output ONLY YAML for this item:

Rating guide:
- 0-blocking: directly causes failure/regression or blocks completion.
- 2-harmful: clear negative impact with strong side effects.
- 4-weak: mostly neutral/minor effect, no clear positive lift.
- 6-moderate: clear but limited positive contribution.
- 8-strong: major positive contribution across key steps.
- 10-critical: decisive enabler for success path.
- Always align score and level; cite concrete evidence.

skill_effects:
  ratings:
    - name: ""
      score: <0|2|4|6|8|10>
      level: <0-blocking|2-harmful|4-weak|6-moderate|8-strong|10-critical>
      evidence: []
      reasoning: ""
  reasoning: ""
""",
    "capability_gap": """Output ONLY YAML for this item:

capability_gap:
  description: ""
  phase: <sense|world_model|decide|value>
  gap_type: <missing_skill|misapplied_skill|insufficient_observation|uncertain>
  recurring_suspected: <true|false>
  confidence: <0.0-1.0>
  evidence: []
  reasoning: ""
""",
    "counterfactual": """Output ONLY YAML for this item:

counterfactual:
  minimal_change: ""
  target_phase: <sense|world_model|decide|value>
  expected_effect: ""
  confidence: <0.0-1.0>
  reasoning: ""
""",
    "uncertainty": """Output ONLY YAML for this item:

uncertainty:
  - item: ""
    reasoning: ""
""",
    "reflection_quality": """Output ONLY YAML for this item:

reflection_quality:
  evidence_coverage: <0.0-1.0>
  attribution_stability: <0.0-1.0>
  likely_overreach: <true|false>
  reasoning: ""
""",
    "swdv_attribution": """Output ONLY YAML for this item:

swdv_attribution:
  sense:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  world_model:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  decide:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
  value:
    status: <strong|partial|weak|uncertain>
    evidence: []
    confidence: <0.0-1.0>
    reasoning: ""
""",
}


# ---------------------------------------------------------------------------
# Variant-aware builders.  Used by AgentLoop.reflect.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReflectionPromptSpec:
    """Result of :func:`build_reflection_prompt_spec`.

    ``intro_prompt`` is the umbrella reflection prompt (analogous to the
    legacy ``REFLECTION_PROMPT`` constant).  ``step_order`` and
    ``step_prompts`` drive the staged YAML generation in
    :meth:`agent.loop.AgentLoop.reflect`.  ``schema`` is one of
    ``"swdv"`` / ``"swdv_partial"`` / ``"no_swdv"`` and is recorded in the
    saved reflection so downstream tooling can detect the schema.
    """

    intro_prompt: str
    step_order: tuple[str, ...]
    step_prompts: dict[str, str]
    schema: str


def _organ_enum(organs: tuple[str, ...]) -> str:
    return "|".join(organs) if organs else "value"


def _full_swdv_intro() -> str:
    return REFLECTION_PROMPT


def _partial_swdv_intro(organs: tuple[str, ...]) -> str:
    enum = _organ_enum(organs)
    organ_list = ", ".join(organs) or "(none)"
    swdv_block_lines = ["swdv_attribution:"]
    for organ in organs:
        swdv_block_lines.append(f"  {organ}:")
        swdv_block_lines.append(f"    status: <strong|partial|weak|uncertain>")
        swdv_block_lines.append(f"    evidence: []")
        swdv_block_lines.append(f"    confidence: <0.0-1.0>")
        swdv_block_lines.append(f'    reasoning: ""')
    swdv_block = "\n".join(swdv_block_lines)
    return f"""\
The episode is complete. Enter Value as a post-hoc reflector and attribution module.

You are NOT a runtime scorer and NOT the action decider. Your job is to compress this
episode into evolution-ready structured evidence.

Ablation note (partial SWDV): only the following cognitive organs are
enabled in this experiment: {organ_list}. Do NOT attribute outcomes or
gaps to disabled organs; treat them as unavailable mechanisms in the
agent's design.

Protocol (strict order):
1) Record outcome using external signals first.
2) Evaluate skill marginal effects using rating tiers (0/2/4/6/8/10).
3) Diagnose capability gap with explicit gap_type, restricted to enabled organs.
4) Provide one minimal counterfactual targeting an enabled organ.
5) Mark uncertainty and reflection_quality.
6) Put SWDV attribution at the end, only for enabled organs.

Rules:
- Evidence first; objective signals first.
- Distinguish "misapplied_skill" from "missing_skill".
- Add `reasoning` under every major item and every enabled SWDV phase.

Output ONLY a YAML block in this exact schema:

```yaml
outcome:
  success: <true|false>
  score: <0.0-1.0>
  source: <benchmark|verifier|execution|user_feedback|self_assessed>
  evidence: []

skills_loaded: []

skill_effects:
  ratings:
    - name: ""
      score: <0|2|4|6|8|10>
      level: <0-blocking|2-harmful|4-weak|6-moderate|8-strong|10-critical>
      evidence: []
      reasoning: ""
  reasoning: ""

capability_gap:
  description: ""
  phase: <{enum}>
  gap_type: <missing_skill|misapplied_skill|insufficient_observation|uncertain>
  recurring_suspected: <true|false>
  confidence: <0.0-1.0>
  evidence: []
  reasoning: ""

counterfactual:
  minimal_change: ""
  target_phase: <{enum}>
  expected_effect: ""
  confidence: <0.0-1.0>
  reasoning: ""

uncertainty:
  - item: ""
    reasoning: ""

reflection_quality:
  evidence_coverage: <0.0-1.0>
  attribution_stability: <0.0-1.0>
  likely_overreach: <true|false>
  reasoning: ""

{swdv_block}
```"""


def _no_swdv_intro() -> str:
    return """\
The episode is complete. Enter post-hoc reflection mode.

You are NOT a runtime scorer and NOT the action decider. Your job is to
compress this episode into evolution-ready structured evidence.

This run uses the no-SWDV ablation: do NOT use sense / world_model /
decide / value attributions. Instead, diagnose failure and propose an
improvement hypothesis directly from outcome and execution evidence.

Protocol (strict order):
1) Record outcome using external signals first.
2) Evaluate skill marginal effects using rating tiers (0/2/4/6/8/10).
3) Describe failure_analysis with concrete evidence.
4) Provide an improvement_hypothesis that suggests how the learned skill
   library could change to help next time.
5) Mark uncertainty and reflection_quality.

Rules:
- Evidence first; objective signals first.
- Skills carry no phase tag in this ablation — focus on what the agent
  actually did and what would have helped.

Output ONLY a YAML block in this exact schema:

```yaml
outcome:
  success: <true|false>
  score: <0.0-1.0>
  source: <benchmark|verifier|execution|user_feedback|self_assessed>
  evidence: []

skills_loaded: []

skill_effects:
  ratings:
    - name: ""
      score: <0|2|4|6|8|10>
      level: <0-blocking|2-harmful|4-weak|6-moderate|8-strong|10-critical>
      evidence: []
      reasoning: ""
  reasoning: ""

failure_analysis:
  description: ""
  evidence: []
  reasoning: ""

improvement_hypothesis:
  proposed_behavior_change: ""
  expected_effect: ""
  confidence: <0.0-1.0>
  reasoning: ""

uncertainty:
  - item: ""
    reasoning: ""

reflection_quality:
  evidence_coverage: <0.0-1.0>
  likely_overreach: <true|false>
  reasoning: ""
```"""


def _partial_step_prompts(organs: tuple[str, ...]) -> dict[str, str]:
    enum = _organ_enum(organs)
    swdv_block_lines = ["swdv_attribution:"]
    for organ in organs:
        swdv_block_lines.append(f"  {organ}:")
        swdv_block_lines.append(f"    status: <strong|partial|weak|uncertain>")
        swdv_block_lines.append(f"    evidence: []")
        swdv_block_lines.append(f"    confidence: <0.0-1.0>")
        swdv_block_lines.append(f'    reasoning: ""')
    swdv_block = "\n".join(swdv_block_lines)
    return {
        "skill_effects": VALUE_STEP_PROMPTS["skill_effects"],
        "capability_gap": (
            "Output ONLY YAML for this item:\n\n"
            "capability_gap:\n"
            '  description: ""\n'
            f"  phase: <{enum}>\n"
            "  gap_type: <missing_skill|misapplied_skill|insufficient_observation|uncertain>\n"
            "  recurring_suspected: <true|false>\n"
            "  confidence: <0.0-1.0>\n"
            "  evidence: []\n"
            '  reasoning: ""\n'
        ),
        "counterfactual": (
            "Output ONLY YAML for this item:\n\n"
            "counterfactual:\n"
            '  minimal_change: ""\n'
            f"  target_phase: <{enum}>\n"
            '  expected_effect: ""\n'
            "  confidence: <0.0-1.0>\n"
            '  reasoning: ""\n'
        ),
        "uncertainty": VALUE_STEP_PROMPTS["uncertainty"],
        "reflection_quality": VALUE_STEP_PROMPTS["reflection_quality"],
        "swdv_attribution": (
            "Output ONLY YAML for this item. Only include the enabled "
            f"organs ({', '.join(organs)}); omit any disabled organ.\n\n"
            f"{swdv_block}\n"
        ),
    }


_NO_SWDV_STEP_PROMPTS: dict[str, str] = {
    "skill_effects": VALUE_STEP_PROMPTS["skill_effects"],
    "failure_analysis": (
        "Output ONLY YAML for this item. Use concrete execution / outcome "
        "evidence; do NOT attribute to SWDV phases.\n\n"
        "failure_analysis:\n"
        '  description: ""\n'
        "  evidence: []\n"
        '  reasoning: ""\n'
    ),
    "improvement_hypothesis": (
        "Output ONLY YAML for this item. Suggest one concrete change to "
        "the learned skill library that would have helped this episode.\n\n"
        "improvement_hypothesis:\n"
        '  proposed_behavior_change: ""\n'
        '  expected_effect: ""\n'
        "  confidence: <0.0-1.0>\n"
        '  reasoning: ""\n'
    ),
    "uncertainty": VALUE_STEP_PROMPTS["uncertainty"],
    "reflection_quality": (
        "Output ONLY YAML for this item:\n\n"
        "reflection_quality:\n"
        "  evidence_coverage: <0.0-1.0>\n"
        "  likely_overreach: <true|false>\n"
        '  reasoning: ""\n'
    ),
}

_NO_SWDV_STEP_ORDER: tuple[str, ...] = (
    "skill_effects",
    "failure_analysis",
    "improvement_hypothesis",
    "uncertainty",
    "reflection_quality",
)


def build_reflection_prompt_spec(config: CognitiveConfig) -> ReflectionPromptSpec:
    """Return prompts/step ordering matching ``config``."""
    if config.mode == MODE_NO_SWDV or not config.use_swdv_reflection:
        return ReflectionPromptSpec(
            intro_prompt=_no_swdv_intro(),
            step_order=_NO_SWDV_STEP_ORDER,
            step_prompts=dict(_NO_SWDV_STEP_PROMPTS),
            schema=MODE_NO_SWDV,
        )
    if config.mode == MODE_PARTIAL_SWDV:
        organs = config.enabled_organs or SWDV_ORGANS
        return ReflectionPromptSpec(
            intro_prompt=_partial_swdv_intro(organs),
            step_order=tuple(VALUE_STEP_ORDER),
            step_prompts=_partial_step_prompts(organs),
            schema=MODE_PARTIAL_SWDV,
        )
    # Default full SWDV — must match the legacy constants verbatim so the
    # default reflection trajectory is unchanged.
    return ReflectionPromptSpec(
        intro_prompt=REFLECTION_PROMPT,
        step_order=tuple(VALUE_STEP_ORDER),
        step_prompts=dict(VALUE_STEP_PROMPTS),
        schema=MODE_FULL_SWDV,
    )


__all__ = [
    "REFLECTION_PROMPT",
    "VALUE_STEP_ORDER",
    "VALUE_STEP_PROMPTS",
    "ReflectionPromptSpec",
    "build_reflection_prompt_spec",
]
