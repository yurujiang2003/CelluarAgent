---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after sensing to determine whether structured skill loading is warranted or lightweight direct execution suffices.

## When to Activate

Load this skill at the start of every episode, immediately after env_observe (or env_reset if problem is already visible).

## Procedure

1. **Extract difficulty signal**: Read problem metadata (difficulty score, domain tags) from observation output. If no explicit difficulty, estimate from problem structure (number of variables, nested operations, multi-step requirements).

2. **Classify into tier**:
   - **Trivial (difficulty < 2)**: Single-step arithmetic, direct recall. No additional skills needed. Proceed directly to env_step.
   - **Moderate (difficulty 2–3)**: Multi-step but straightforward. Load `verify-before-submit` before answering. Skip `problem-solving-init`.
   - **Hard (difficulty >= 3)**: Complex decomposition required. Load `problem-solving-init` for structured approach AND `verify-before-submit` before final answer.

3. **Optimize observation**: If env_reset output already contains the full problem statement, skip redundant env_observe call for trivial-tier problems.

4. **Log triage result**: Briefly note the tier and which skills will be loaded (if any) before proceeding. This creates a traceable decision record.

## Decision Matrix

| Difficulty Tier | problem-solving-init | verify-before-submit | Skip env_observe |
|-----------------|---------------------|---------------------|------------------|
| Trivial (<2)    | No                  | No                  | Yes (if redundant)|
| Moderate (2–3)  | No                  | Yes                 | No               |
| Hard (>=3)      | Yes                 | Yes                 | No               |

## Anti-Patterns

- Do NOT skip triage on easy problems — consistent triage builds the habit that prevents missing skill-loading on hard problems.
- Do NOT load problem-solving-init for trivial problems — it adds overhead with no benefit.
- Do NOT skip verify-before-submit on moderate/hard problems — the value phase is the last defense against computation errors.

## Rationale

Episodes 131–135 demonstrated perfect performance on trivial (difficulty 1.5) problems with no skill loading, but the value phase was consistently weak (no verification) and sense was consistently partial (no difficulty assessment). This skill ensures that as difficulty increases, the appropriate scaffolding is automatically activated rather than relying on ad-hoc recognition.