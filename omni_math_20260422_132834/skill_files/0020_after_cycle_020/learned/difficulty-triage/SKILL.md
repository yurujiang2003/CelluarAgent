---
name: difficulty-triage
layer: learned
phase: sense
description: Systematic difficulty assessment and skill-loading triage performed immediately after env_reset. Extracts problem metadata (difficulty score, domain, topic), classifies problem complexity, and recommends which skills to load based on thresholds.
trigger: After env_reset, before env_observe or any solution attempt
---

# Difficulty Triage

## Purpose
Ensure every problem receives a structured difficulty assessment before solving, so that skill loading is driven by evidence rather than skipped by default.

## Protocol

### Step 1: Extract Problem Metadata
After env_reset, identify and record:
- **Difficulty score** (numeric, if available)
- **Domain** (e.g., Prealgebra, Number Theory, Combinatorics)
- **Topic** (e.g., Fractions, Modular Arithmetic, Counting)
- **Problem structure signals** (single-step vs multi-step, computation vs proof)

### Step 2: Classify Complexity
Assign a complexity tier based on the metadata:

| Tier | Difficulty Range | Description |
|------|-----------------|-------------|
| Trivial | 0.0–2.0 | Single-step, routine arithmetic or recall |
| Moderate | 2.0–4.0 | Multi-step reasoning, standard technique application |
| Hard | 4.0–6.0 | Non-standard reasoning, multiple technique integration |
| Olympiad | 6.0+ | Insight-required, novel combinations, proof construction |

### Step 3: Skill Loading Recommendation
Based on the complexity tier, recommend skill loading:

- **Trivial**: No skills required. Proceed directly. Verify-before-submit optional.
- **Moderate**: Load `problem-solving-init`. Consider `verify-before-submit`.
- **Hard**: Load `problem-solving-init` and `verify-before-submit`. Use `decide` cognitive skill for action planning.
- **Olympiad**: Load `problem-solving-init` and `verify-before-submit`. Use full SWDV cognitive stack. Plan multiple solution approaches before committing.

### Step 4: Output Triage Summary
Produce a brief triage statement:
```
TRIAGE: [domain/topic] | difficulty=[score] | tier=[Trivial/Moderate/Hard/Olympiad] | skills_to_load=[list] | approach_hint=[one-line strategy note]
```

## Anti-Patterns to Avoid
- **Skipping triage on easy-looking problems**: Difficulty perception is unreliable before metadata extraction. Always triage.
- **Loading all skills regardless**: Over-loading skills on trivial problems wastes context. Respect tier thresholds.
- **Ignoring domain signals**: Domain knowledge (e.g., "Number Theory" vs "Prealgebra") is often more predictive of needed approach than difficulty alone.

## Notes
- This skill does not solve the problem—it only ensures the agent enters the solve phase with appropriate tooling.
- If difficulty metadata is unavailable, estimate tier from problem text length, number of variables, and structural complexity.
- Re-triage if initial approach fails and backtracking occurs.