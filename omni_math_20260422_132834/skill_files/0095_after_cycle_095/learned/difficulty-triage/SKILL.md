---
name: difficulty-triage
layer: learned
phase: sense
version: 2
---

# Difficulty Triage

## Purpose
Quickly assess problem difficulty from metadata and problem statement to gate skill-loading decisions. Prevents unnecessary overhead on trivial problems while ensuring structured support activates for harder ones.

## When to Load
Load this skill immediately after env_observe() returns problem metadata. **Always load** — it is lightweight and its purpose is to determine whether additional skills are needed.

## Protocol

### Step 1: Read Difficulty Signal
- Extract `difficulty` from env_observe() metadata.
- If no difficulty field is present, estimate from problem complexity (number of variables, operations, domain).

### Step 2: Classify and Act

| Difficulty | Level | Skill-Loading Decision |
|---|---|---|
| < 2.5 | Trivial | No additional skills needed. Solve directly. |
| 2.5 – 4.0 | Moderate | Load `verify-before-submit`. Consider `problem-solving-init` if multi-step reasoning is required. |
| > 4.0 | Hard | Load `problem-solving-init` + `verify-before-submit`. Plan verification checkpoints at each sub-task. |

### Step 3: Record Triage Decision
- Briefly note the difficulty level and which skills (if any) to load next.
- This ensures deliberate skill-loading rather than accidental omission.
- Example: "difficulty=3.2 (moderate) → loading verify-before-submit"

## Anti-Patterns
- Loading `problem-solving-init` for difficulty < 2.5 — wastes capacity on problems solvable by direct computation.
- Skipping triage entirely — risks missing verification on moderate problems where computation errors become probable.
- Loading `verify-before-submit` for difficulty < 2.0 — marginal overhead with near-zero benefit.
- Not recording the triage decision — makes it impossible to audit whether skill-loading was deliberate or omitted.

## Rationale
This skill is the sense-phase gateway for all learned skill activation. Without it, the agent has no structured mechanism to decide when skill augmentation is warranted, leading to either no skills loaded (current pattern) or unnecessary overhead. Proper triage ensures the right skills activate at the right difficulty threshold.