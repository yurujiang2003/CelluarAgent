---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observing the problem (via env_observe) and before deciding on skill loading and solution strategy.

## When to Apply

Always. This skill should be loaded at the start of every episode during the sense phase, before any problem-solving begins.

## Protocol

1. **Read problem metadata**: Extract difficulty score, domain, and subdomain from env_observe output.

2. **Classify difficulty tier**:
   - **Trivial (difficulty < 2)**: Basic arithmetic or single-step problems. No additional skills required. Proceed directly to computation and submit.
   - **Moderate (2 ≤ difficulty < 4)**: Multi-step reasoning required. Load `verify-before-submit` to catch computation errors before submission. Consider loading `problem-solving-init` if the problem involves unfamiliar subdomains.
   - **Hard (difficulty ≥ 4)**: Complex, multi-step, or olympiad-level problems. Load both `problem-solving-init` and `verify-before-submit`. Decompose before executing.

3. **Explicit triage statement**: Before proceeding, briefly note the assessed tier and which skills will be loaded (if any). This creates a deliberate checkpoint rather than an implicit skip.

4. **Load recommended skills**: Based on the tier, load the appropriate skills before moving to the decide phase.

## Decision Table

| Difficulty | Skills to Load | Verification Needed |
|------------|---------------|-------------------|
| < 2        | None          | Optional          |
| 2–3.9      | verify-before-submit | Yes         |
| ≥ 4        | problem-solving-init, verify-before-submit | Yes |

## Key Principle

The cost of loading and running a skill is low; the cost of submitting a wrong answer is high. When in doubt about difficulty, round up to the next tier and load the additional skill.
