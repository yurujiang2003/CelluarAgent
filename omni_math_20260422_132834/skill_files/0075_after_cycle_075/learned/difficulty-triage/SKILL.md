---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation to calibrate effort and skill loading.

## Protocol

1. **Read the problem statement fully** — do not skip or skim.
2. **Classify difficulty** using these criteria:
   - **Trivial (difficulty < 2):** Single-step arithmetic, direct lookup, obvious answer. → Skip skill loading. Solve directly.
   - **Moderate (difficulty 2–4):** Multi-step reasoning, requires decomposition or strategy selection. → Load `problem-solving-init` and `verify-before-submit`.
   - **Hard (difficulty ≥ 4):** Complex multi-step, ambiguous, or novel reasoning chains. → Load `problem-solving-init`, `verify-before-submit`, and consider additional domain-specific skills.
3. **If difficulty metadata is unavailable**, estimate based on:
   - Number of distinct concepts involved
   - Whether sub-problem decomposition is required
   - Whether intermediate results must be tracked across steps
4. **Explicitly state your triage decision** before proceeding (e.g., "Triage: trivial — solving directly without skill loading" or "Triage: moderate — loading problem-solving-init and verify-before-submit").

## Decision Rules

| Estimated Difficulty | Skills to Load | Verification |
|---------------------|----------------|--------------|
| Trivial (< 2) | None | Skip |
| Moderate (2–4) | problem-solving-init, verify-before-submit | Required |
| Hard (≥ 4) | problem-solving-init, verify-before-submit + domain skills | Required |

## Anti-Patterns

- **Skipping triage entirely** — even trivial problems benefit from a 1-sentence triage statement to build discipline.
- **Over-investing on trivial problems** — do not load skills or verify on difficulty < 2 unless you are uncertain of your answer.
- **Under-investing on moderate/hard problems** — failing to load skills on harder problems is the primary risk this skill prevents.

## Rationale

Episodes 71–75 all succeeded on trivial problems (difficulty 1.5) without skill loading, but the sense phase was consistently rated 'uncertain' because no explicit triage reasoning was documented. This skill makes the triage decision explicit and systematic, ensuring that harder problems automatically trigger appropriate skill loading and verification.