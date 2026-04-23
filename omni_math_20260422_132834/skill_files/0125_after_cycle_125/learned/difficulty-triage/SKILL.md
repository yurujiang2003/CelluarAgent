---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

## Purpose
Quickly assess problem difficulty and complexity at the start of each episode to determine whether specialized skills are needed, and if so, which ones.

## When to Apply
Always apply at the sense phase, immediately after observing the problem via env_observe. This is the first learned skill to consider loading for every episode.

## Procedure

1. **Read the problem statement** carefully from env_observe output.
2. **Estimate difficulty** on a 1–5 scale:
   - **1–2 (Trivial):** Single-step arithmetic, simple recall, or direct lookup. No skill loading needed beyond this triage.
   - **3 (Moderate):** Multi-step reasoning, requires decomposition or intermediate calculations. Load `problem-solving-init`.
   - **4–5 (Hard):** Complex multi-step problems, unfamiliar domains, or problems requiring careful verification. Load `problem-solving-init` and `verify-before-submit`.
3. **Act on the triage result:**
   - For difficulty < 3: Proceed directly with computation and submission. No additional skill loading required.
   - For difficulty >= 3: Load `problem-solving-init` before proceeding to the decide phase.
   - For difficulty >= 4: Also load `verify-before-submit` for pre-submission checking.
4. **Document the triage** briefly in your reasoning: state the estimated difficulty and the skills (if any) you decided to load.

## Decision Criteria
- Number of distinct reasoning steps required
- Whether multiple domains or concepts are involved
- Whether errors would be costly or hard to detect
- Familiarity with the problem type

## Anti-Patterns
- Skipping triage entirely, even on easy problems — a quick difficulty estimate builds the habit for harder episodes.
- Over-loading skills on trivial problems — if difficulty is < 3, direct execution is more efficient.
- Under-loading on moderate+ problems — failing to load `problem-solving-init` when difficulty >= 3 risks disorganized reasoning and the value-phase gaps repeatedly observed in reflections.