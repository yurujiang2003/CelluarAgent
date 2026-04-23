---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation to determine whether skill augmentation is needed before solving.

## When to Activate

Always activate during the sense phase, after calling env_reset and env_observe to read the problem statement.

## Procedure

1. **Read problem metadata**: Extract difficulty score and domain from the problem statement returned by env_observe.

2. **Classify difficulty**:
   - **Low (difficulty < 2.0)**: Problem is trivially solvable with baseline arithmetic/reasoning. No additional skills needed. Proceed directly to computation and submission.
   - **Medium (2.0 ≤ difficulty < 4.0)**: Problem may require structured decomposition. Load `problem-solving-init` at the decide phase. Load `verify-before-submit` at the value phase.
   - **High (difficulty ≥ 4.0)**: Problem requires full skill stack. Load `problem-solving-init` at decide phase and `verify-before-submit` at value phase. Plan for multi-step reasoning with verification checkpoints.

3. **Explicitly log the triage decision**: Before proceeding, state the difficulty level, classification, and which skills (if any) will be loaded. This creates an auditable trail confirming the sense phase was deliberately executed.

4. **Flag value-phase requirement**: If difficulty ≥ 2.0, note that `verify-before-submit` should be loaded before answer submission. Even at medium difficulty, verification catches computation errors that are invisible during quick mental math.

## Decision Rules

- If difficulty metadata is unavailable, default to medium classification and load `problem-solving-init`.
- If the problem involves multi-step reasoning, fraction operations requiring common denominators beyond simple cases, or algebraic manipulation, upgrade classification by one tier regardless of difficulty score.
- Never skip triage — even when the problem looks easy, the explicit classification step ensures skill-loading discipline for harder episodes.

## Output

A triage record containing:
- Difficulty score observed
- Classification tier (low / medium / high)
- Skills to load in subsequent phases (decide, value)
- Any domain-specific upgrade reasoning