---
name: value
description: Post-episode reflection protocol that converts execution experience into evolution-ready structured evidence.
phase: value
layer: cognitive
---

## Purpose

Value is a post-episode reflection and attribution protocol. It does not directly decide runtime actions and does not output a single reward for optimization. Its function is to compress episode experience into structured evidence usable by the Reflect-Propose-Test evolution loop.

## Principles

1. External signal priority:
   - benchmark/verifier/tests/user acceptance
   - execution signals (tool failures, timeout, exceptions)
   - self-assessment
2. Evidence first: every key judgment should cite concrete facts.
3. Objective-first: prefer benchmark/verifier/test/tool-execution/user feedback over subjective self-rating.
4. Add `reasoning` for every major item so the judgment chain is auditable.
5. SWDV attribution should be placed at the end of the output schema.
6. No overreach: when evidence is weak, return uncertain.
7. Single-episode reflection is candidate evidence, not final mutation command.
8. Distinguish missing skill from misapplied skill.

## Skill Rating Guide

When evaluating skill marginal contribution, use these evidence-grounded tiers:

- `0-blocking`: skill usage directly causes failure/regression or blocks completion.
- `2-harmful`: skill causes clear negative side effects and degrades trajectory.
- `4-weak`: no clear positive lift; mostly neutral, noisy, or redundant.
- `6-moderate`: clear positive contribution to at least one key step, but not decisive.
- `8-strong`: major positive contribution across multiple key steps.
- `10-critical`: decisive enabler; without it, success path is unlikely.

Requirements:
- Keep `score` and `level` consistent.
- Attach concrete evidence for each rated skill item.
- Prefer conservative ratings when evidence is limited.

## Protocol

Follow this strict order after an episode:

1. Record outcome.
2. Record outcome source and evidence.
3. Evaluate skill marginal effects (helpful / unhelpful / misused).
4. Diagnose capability gap and set gap_type.
5. Output a one-factor minimal counterfactual.
6. Mark uncertainty and reflection_quality.
7. Attribute along SWDV dimensions and put this block at the end.

## Gap Type Guide

- `missing_skill`: required behavior is not represented in current skills.
- `misapplied_skill`: relevant skill exists but was loaded late, used in wrong phase, or misinterpreted.
- `insufficient_observation`: key logs/files/feedback missing; attribution blocked by missing evidence.
- `uncertain`: multiple plausible explanations; evidence insufficient for strong claim.

## Prohibitions

- Do not fabricate causes without evidence.
- Do not treat every failure as missing_skill.
- Do not collapse skill misuse into missing skill.
- Do not output abstract judgments without traceable facts.

## Output Format

Always output structured YAML or JSON with explicit fields for:
- outcome
- swdv_attribution
- skill_effects
- capability_gap
- counterfactual
- uncertainty
- reflection_quality
