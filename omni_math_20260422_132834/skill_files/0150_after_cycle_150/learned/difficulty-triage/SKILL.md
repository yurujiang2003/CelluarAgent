---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation to calibrate effort and skill-loading strategy.

## When to Use
Always invoke at the sense phase after env_observe, before proceeding to reasoning or action.

## Protocol

1. **Read problem metadata**: Extract difficulty score, domain, and subdomain from the observed problem statement.
2. **Classify difficulty**:
   - **Trivial (difficulty < 2)**: Proceed directly with minimal tool calls. No additional skill loading needed. Skip to env_step after computing answer.
   - **Moderate (difficulty 2–4)**: Load `verify-before-submit` at the value phase. Perform computation, then verify before submitting.
   - **Hard (difficulty >= 4)**: Load `problem-solving-init` at the decide phase AND `verify-before-submit` at the value phase. Decompose problem, plan action sequence with checkpoints, and verify before submitting.
3. **Output triage decision**: Explicitly state the difficulty classification and which skills (if any) will be loaded for subsequent phases.

## Decision Rules
- When in doubt about difficulty, classify one level higher — over-preparation costs tokens but under-preparation costs correctness.
- If the problem involves multi-step reasoning, algebraic manipulation beyond simple arithmetic, or any domain unfamiliarity, treat as moderate or higher.
- Trivial classification should only be used when the answer is computable in a single arithmetic step with high confidence.

## Rationale
This skill acts as the sense-phase gatekeeper for the learned skill pipeline. Without it, the agent has no structured mechanism to decide whether verification or structured problem-solving is needed, leading to either unnecessary overhead on easy problems or missing safeguards on hard ones.