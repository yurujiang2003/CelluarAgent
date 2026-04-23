---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Early problem-complexity assessment protocol executed after initial environment observation.

## Purpose
Classify problem difficulty and determine which downstream skills to load. Avoids unnecessary cognitive overhead on easy problems while ensuring adequate skill support on harder ones.

## Procedure

### Step 1: Extract Problem Metadata
From env_reset / env_observe output, identify:
- Difficulty score
- Problem domain (e.g., prealgebra, algebra, geometry)
- Problem type (e.g., equation solving, word problem)

### Step 2: Classify Triage Tier

| Tier | Difficulty Range | Classification |
|------|-----------------|----------------|
| 1    | < 2.0           | Trivial        |
| 2    | 2.0 – 4.0       | Moderate       |
| 3    | >= 4.0          | Hard           |

### Step 3: Determine Skill Loading

**Tier 1 (Trivial):**
- Skip all skill loading
- Proceed directly to computation and submission
- No verification needed (error likelihood is negligible)

**Tier 2 (Moderate):**
- Load `verify-before-submit` for value phase
- Compute answer, then verify before submission
- Skip problem-solving-init (decomposition not needed)

**Tier 3 (Hard):**
- Load `problem-solving-init` for decide phase
- Load `verify-before-submit` for value phase
- Decompose problem, plan action sequence, verify at checkpoints

### Step 4: Skip Redundant Observation
If env_reset already returned the complete problem statement with all metadata, skip env_observe to save one tool call.

## Signals for Re-triage
If during execution you encounter unexpected complexity (e.g., multiple steps needed, intermediate errors), escalate tier:
- Tier 1 → Tier 2 if computation requires 2+ steps or you are uncertain
- Tier 2 → Tier 3 if problem resists initial approach or requires decomposition

## Anti-patterns
- Do NOT load problem-solving-init for Tier 1 problems — adds overhead with no benefit
- Do NOT skip verify-before-submit for Tier 2+ problems — unverified answers on moderate/hard problems risk avoidable errors
- Do NOT call env_observe when env_reset already provided full problem text and metadata