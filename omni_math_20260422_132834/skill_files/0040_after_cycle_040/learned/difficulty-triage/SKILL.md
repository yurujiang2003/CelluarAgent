---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Systematic difficulty assessment and skill-loading triage performed **immediately after every env_reset**. This skill MUST be loaded on every episode without exception — it is the gateway skill that determines what other skills are needed.

## When to Load

**ALWAYS** load this skill immediately after `env_reset()`. There are no exceptions. Even for trivial problems, loading this skill establishes consistent sense-phase discipline and confirms the difficulty classification explicitly rather than leaving it implicit.

## Protocol

### Step 1: Extract Problem Metadata

After `env_reset()`, extract and record:
- **Difficulty score** (numeric, from problem metadata or observation)
- **Domain** (e.g., Prealgebra, Algebra, Number Theory)
- **Topic** (e.g., Fractions, Equations, Combinatorics)
- **Problem type** (e.g., computation, proof, word problem)

### Step 2: Classify Difficulty Tier

| Tier | Difficulty Range | Label |
|------|-----------------|-------|
| 1 | 0.0 – 1.9 | Trivial |
| 2 | 2.0 – 2.9 | Easy |
| 3 | 3.0 – 3.9 | Moderate |
| 4 | 4.0 – 4.9 | Hard |
| 5 | 5.0+ | Very Hard |

### Step 3: Recommend Skills Based on Tier

Use this table to determine which additional skills to load:

| Tier | difficulty-triage | verify-before-submit | problem-solving-init |
|------|-------------------|---------------------|---------------------|
| 1 (Trivial) | ✅ (already loaded) | ⚪ Optional | ❌ Skip |
| 2 (Easy) | ✅ (already loaded) | ✅ Load | ❌ Skip |
| 3 (Moderate) | ✅ (already loaded) | ✅ Load | ✅ Load |
| 4 (Hard) | ✅ (already loaded) | ✅ Load | ✅ Load |
| 5 (Very Hard) | ✅ (already loaded) | ✅ Load | ✅ Load |

**Critical**: For Tier 2+, `verify-before-submit` MUST be loaded. The value phase is the most common failure point — answers are submitted without verification, and errors that could be caught go undetected. This skill creates the sense→value pipeline.

### Step 4: Output Triage Summary

Before proceeding to solve, produce a brief triage summary:

```
TRIAGE: difficulty=X.X | tier=N | domain=... | topic=...
RECOMMENDED SKILLS: [list]
SKIPPING: [list]
RATIONALE: [1 sentence why these skills are/aren't needed]
```

## Anti-Patterns to Avoid

1. **Skipping triage on easy problems**: Even trivial problems should be explicitly classified. The habit of loading this skill every time ensures it is available when a problem that looks easy turns out to be hard.
2. **Skipping verify-before-submit on Tier 2+**: The value phase weakness is the most consistent gap observed. Always load verification for non-trivial problems.
3. **Loading problem-solving-init on trivial problems**: This adds unnecessary overhead for problems that can be solved directly.

## Notes

- This skill is the single entry point for all skill-loading decisions. By always loading it first, you ensure no episode proceeds without structured sense-phase observation.
- The verify-before-submit recommendation for Tier 2+ addresses a recurring weakness: answers are frequently submitted without any pre-submission check, which is harmless on trivial problems but causes preventable failures on harder ones.
- If difficulty metadata is unavailable, estimate from problem content and default to Tier 2 (load verify-before-submit as a safety measure).