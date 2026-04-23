---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after sensing to determine the appropriate level of skill augmentation and verification before execution.

## When to Apply

Apply this skill during the sense phase, right after env_reset/env_observe returns problem metadata (difficulty score, domain, type). Use it for every problem to make an explicit, structured triage decision.

## Procedure

1. **Read difficulty score** from problem metadata. If not available, estimate from problem statement characteristics (number of variables, operations, steps required).

2. **Classify into a tier:**
   - **Trivial (difficulty < 2.0):** Single-step arithmetic, simple lookups, direct recall. Proceed directly to solve with no skill loading. Skip verify-before-submit.
   - **Moderate (difficulty 2.0–3.5):** Multi-step reasoning, intermediate calculations, moderate chance of error. Load verify-before-submit. Consider problem-solving-init if decomposition is needed.
   - **Hard (difficulty > 3.5):** Complex multi-step reasoning, unfamiliar domains, high error probability. Load both problem-solving-init and verify-before-submit. Plan verification checkpoints within the solution.

3. **Load skills based on tier** before proceeding to the decide phase.

4. **Record the triage decision** mentally: "Problem is [tier], difficulty [score], loading [skills list]." This makes the decision auditable.

## Decision Rules

- When in doubt between two tiers, round up (load more skills rather than fewer).
- If the problem involves fractions, algebraic manipulation, or multi-step logic, treat as at least Moderate regardless of difficulty score.
- If a previous similar problem was solved incorrectly, escalate the tier by one level.
- Trivial-tier problems should use the minimal tool sequence: env_reset → (env_observe only if reset output was incomplete) → env_step.

## Output

An explicit triage classification and skill-loading plan that feeds into the decide phase.

## Anti-Patterns

- Loading no skills reflexively without assessing difficulty (leads to unforced errors on moderate/hard problems).
- Loading all skills on every problem regardless of difficulty (wastes tool calls on trivial problems).
- Skipping triage because a problem "looks easy" (appearance can be deceptive; use the metadata).