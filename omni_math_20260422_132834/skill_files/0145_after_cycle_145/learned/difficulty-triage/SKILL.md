---
name: difficulty-triage
layer: learned
phase: sense
created: 2025-01-01
last_modified: 2025-06-19
evolution_score: 0.3
dependencies: []
---

# Difficulty Triage

## Purpose
Systematically assess problem difficulty and domain at the start of each episode to decide whether skill loading is warranted. Prevents both under-preparation (skipping skills on hard problems) and over-preparation (loading skills unnecessarily on trivial problems).

## When to Activate
ALWAYS activate this skill at the beginning of the sense phase, before any other skill loading decisions. This is the first learned skill to invoke after env_reset.

## Protocol

### Step 1: Observe Problem Metadata
After env_reset, extract and record:
- Problem difficulty score (if available from metadata)
- Domain/topic classification
- Problem type (e.g., equation solving, proof, word problem)
- Number of distinct concepts involved

### Step 2: Classify Difficulty Tier
Assign the problem to one of three tiers:

| Tier | Difficulty Range | Skill Loading Decision |
|------|-----------------|----------------------|
| Easy | difficulty < 2.0 | Skip skill loading; solve directly |
| Medium | 2.0 ≤ difficulty < 4.0 | Load problem-solving-init; consider verify-before-submit |
| Hard | difficulty ≥ 4.0 | Load problem-solving-init AND verify-before-submit; plan multi-step verification checkpoints |

If difficulty metadata is unavailable, estimate tier based on:
- Number of steps in the solution path
- Number of distinct concepts required
- Whether the problem requires multi-step reasoning or just recall/arithmetic

### Step 3: Record Triage Decision
Explicitly state in your reasoning:
- "Difficulty triage: [Easy/Medium/Hard] (estimated difficulty: X.X) — [skill loading plan]"

This creates a traceable decision that can be evaluated in the value phase.

### Step 4: Execute Skill Loading
Based on the tier classification, load the appropriate skills before proceeding to the decide phase.

## Anti-Patterns to Avoid
- Do NOT skip triage even on apparently simple problems — consistent process prevents misses on deceptively hard problems.
- Do NOT over-rely on difficulty metadata alone; also consider problem structure.
- Do NOT load all skills by default; triage is meant to be selective.

## Success Criteria
- Every episode begins with an explicit difficulty triage statement.
- Skills are loaded proportionally to problem difficulty.
- Easy problems are solved efficiently without unnecessary overhead.
- Hard problems receive structured support from appropriate skills.