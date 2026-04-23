---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Systematic sense-phase protocol for assessing problem difficulty and determining whether skill loading is warranted before solving.

## When to Load
Load this skill at the **start of every episode** during the sense phase, immediately after `env_observe` returns the problem statement.

## Protocol

### Step 1: Problem Classification
After receiving the problem statement, assess:
- **Domain**: What type of problem is this? (e.g., arithmetic, algebra, geometry, combinatorics, logic)
- **Difficulty estimate**: Rate difficulty on a scale (1–5) based on:
  - Number of reasoning steps or concepts required
  - Whether decomposition into sub-problems is needed
  - Whether verification requires back-substitution or sanity checks
  - Presence of edge cases, traps, or non-obvious constraints

### Step 2: Triage Decision
Based on the difficulty assessment:

| Difficulty | Action |
|---|---|
| < 2.0 | Solve directly. No additional skills needed. |
| 2.0–2.9 | Load `verify-before-submit` before submitting answer. Consider `problem-solving-init` if multi-step reasoning is required. |
| ≥ 3.0 | Load `problem-solving-init` for structured decomposition AND `verify-before-submit` for pre-submission checking. |

### Step 3: Execute Decision
- If skills are warranted: load them now, before proceeding to the decide phase.
- If no skills are warranted: proceed directly to computation and submission.
- Record the triage outcome briefly (domain, estimated difficulty, skills-to-load or "none") to make the assessment explicit and auditable.

## Purpose
- Prevents accidental omission of skill loading on harder problems by making the skip-or-load decision deliberate.
- Makes the "skip skills" decision a conscious assessment rather than default behavior that happens to match task demands.
- Establishes a consistent, scalable sense-phase habit that works correctly for both easy and hard problems.