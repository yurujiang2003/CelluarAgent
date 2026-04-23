---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observing the environment, then recommend downstream skill loading based on the assessed level.

## When to Activate

Always activate this skill during the sense phase after calling env_observe. It adds negligible overhead and provides structured difficulty awareness that drives all subsequent skill-loading decisions.

## Procedure

1. **Parse the problem statement** returned by env_observe. Identify the domain (e.g., Prealgebra, Algebra, Geometry, Number Theory) and the problem type.

2. **Estimate difficulty** on a 1–5 scale:
   - **1–2 (Trivial):** Single-step arithmetic, basic definitions, direct recall. Requires no structured methodology.
   - **3 (Moderate):** Multi-step reasoning, requires decomposition or careful algebraic manipulation. Skill loading recommended.
   - **4–5 (Hard):** Complex multi-step reasoning, requires hypothesis testing, verification checkpoints, and possibly iterative approaches. Full skill stack strongly recommended.

3. **Recommend skill loading based on difficulty:**
   - **Difficulty < 3:** No additional skills needed. Proceed directly to solve. Skip skill loading to minimize overhead.
   - **Difficulty >= 3:** Load `problem-solving-init` (decide phase) for structured decomposition and action planning.
   - **Difficulty >= 3:** Load `verify-before-submit` (value phase) for pre-submission correctness checks.
   - **Difficulty >= 4:** Strongly recommend both skills above plus explicit verification checkpoints within the action plan.

4. **Output a triage summary** before proceeding: state the estimated difficulty, domain, and any skills recommended for loading. This creates an explicit decision trail rather than an implicit skip.

## Key Principle

The cost of loading this skill on trivial problems is near-zero, but the cost of skipping difficulty assessment on hard problems can be significant (errors, missed verification, poor decomposition). Always triage — the triage itself is cheap; the consequences of not triaging are not.

## Anti-Patterns to Avoid

- Skipping triage entirely because a problem "looks easy" — appearance can be deceptive.
- Loading full skill stack on trivial problems — wastes tokens and adds unnecessary overhead.
- Failing to load verify-before-submit on moderate+ problems — this was the most common value-phase gap observed in recent episodes.