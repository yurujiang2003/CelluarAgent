---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Quickly assess the difficulty of a problem after initial observation to determine whether structured skill loading and decomposition are needed, or whether direct execution suffices.

## When to Load

Load this skill immediately after env_observe() when the problem statement has been retrieved and before any solve attempt. It is especially important when the problem type or difficulty is ambiguous.

## Protocol

1. **Read the problem statement** carefully and identify the domain (e.g., algebra, geometry, combinatorics).
2. **Estimate difficulty** on a 1–5 scale:
   - **1–2 (Trivial):** Single-step arithmetic, basic recall, or straightforward computation. No decomposition or additional skill loading needed. Proceed directly to solving.
   - **3 (Moderate):** Multi-step reasoning required, but a clear solution path exists. Consider loading `problem-solving-init` for structured decomposition. Consider loading `verify-before-submit` for a pre-submission check.
   - **4–5 (Hard):** Complex, multi-concept, or non-obvious solution path. Always load `problem-solving-init` and `verify-before-submit`. Plan for iterative reasoning with checkpoints.
3. **Log the triage result** as part of your internal reasoning (e.g., "Triage: difficulty=2, domain=fractions, strategy=direct-solve").
4. **Route based on triage:**
   - Trivial → skip further skill loading, solve directly.
   - Moderate → load targeted skills as identified.
   - Hard → load full structured problem-solving pipeline.

## Key Principles

- Triage should be fast (one pass over the problem). Do not re-read or deliberate extensively.
- When in doubt, round difficulty up — it is cheaper to load an unnecessary skill than to skip a needed one.
- The triage decision is reversible; if direct solve fails on a supposedly trivial problem, escalate by loading skills on the next attempt.