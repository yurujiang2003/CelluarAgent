---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after sensing to make an explicit, calibrated skill-loading decision.

## When to Apply

Always. Execute this protocol as the first action after env_observe returns the problem statement and metadata.

## Protocol

1. **Extract difficulty signal**: Read the `difficulty` field from problem metadata. If unavailable, estimate from problem content (single-step arithmetic → low; multi-step reasoning → medium; proof or multi-constraint → high).

2. **Classify into tier**:
   - **Low** (difficulty < 3): Single-step or routine computation. Baseline competence is sufficient.
   - **Medium** (3 ≤ difficulty < 5): Multi-step reasoning with potential pitfalls. Skill support recommended.
   - **High** (difficulty ≥ 5): Complex, multi-constraint, or novel reasoning. Full skill stack required.

3. **Select skill-loading plan based on tier**:
   - **Low**: No mandatory skills. Optionally load `verify-before-submit` if computation involves fractions, negatives, or common error patterns. Skip `problem-solving-init`.
   - **Medium**: Load `verify-before-submit`. Consider `problem-solving-init` if the problem requires decomposition.
   - **High**: Load both `problem-solving-init` and `verify-before-submit`.

4. **Record triage decision**: Before proceeding to the world-model phase, note: "Difficulty triage: [tier] (difficulty=[value]). Skill plan: [list skills to load or 'none — baseline sufficient']."

## Decision Rationale

- Explicit triage prevents two failure modes: (a) wasting overhead on trivial problems by loading unnecessary skills, and (b) skipping verification on problems where it would catch errors.
- The verify-before-submit skill is cheap to load and high-value even on medium problems — it catches computation and reasoning errors before they become final.
- Low-difficulty problems that are solved in a single step can skip verification, but if any doubt exists about correctness, load verify-before-submit anyway.

## Anti-Patterns

- Do not skip triage entirely and proceed directly to solving — this produces implicit rather than deliberate skill decisions.
- Do not load all skills on every problem — overhead accumulates and reduces action efficiency.
- Do not assume low difficulty means verification is never needed — fraction arithmetic at difficulty ~2 still benefits from back-substitution checks.