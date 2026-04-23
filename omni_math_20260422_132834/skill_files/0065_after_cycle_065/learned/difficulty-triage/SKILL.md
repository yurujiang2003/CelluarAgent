---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation to determine whether skill loading is warranted before proceeding to solve.

## When to Activate

Load this skill during the sense phase for EVERY problem, immediately after env_observe returns the problem statement.

## Triage Protocol

1. **Read the problem statement** returned by env_reset or env_observe.
2. **Estimate difficulty** on a 1-5 scale based on:
   - Number of distinct concepts or operations required
   - Whether multi-step reasoning is needed (vs. single-step computation)
   - Presence of unfamiliar or advanced domain terminology
   - Whether the problem requires combining multiple sub-problems
3. **Classify into a tier:**
   - **Tier 1 (difficulty < 2):** Trivial — single-step, familiar operation. Skip skill loading. Solve directly.
   - **Tier 2 (difficulty 2-3):** Moderate — multi-step but straightforward. Load `verify-before-submit` before answering.
   - **Tier 3 (difficulty >= 3):** Hard — complex decomposition needed. Load BOTH `problem-solving-init` AND `verify-before-submit` before solving.

## Output

State your triage decision explicitly before proceeding:
```
Triage: Tier N (difficulty ~X.Y) → [no skills | verify-before-submit | problem-solving-init + verify-before-submit]
```

## Rationale

Trivial problems (Tier 1) are solved efficiently without skill overhead. Moderate problems (Tier 2) benefit from pre-submission verification to catch computation errors. Hard problems (Tier 3) require structured decomposition before solving AND verification before submitting. This triage prevents both under-loading (missing skills on hard problems) and over-loading (wasting turns on easy problems).
