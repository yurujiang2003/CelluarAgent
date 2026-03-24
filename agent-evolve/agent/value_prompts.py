"""Prompt templates for Value reflection flow."""

from __future__ import annotations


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

