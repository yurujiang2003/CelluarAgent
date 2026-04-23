---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation to determine the appropriate skill-loading strategy before proceeding to the decide phase.

## When to Activate

Load this skill at the sense phase for EVERY problem, regardless of apparent simplicity. Consistent triage prevents the reflexive skip-skill pattern that works on easy problems but fails on harder ones.

## Triage Protocol

1. **Extract difficulty signal**: After env_observe, identify the difficulty rating from the problem metadata or estimate it from problem characteristics (number of variables, presence of nested operations, multi-step reasoning required).

2. **Classify into tier**:
   - **Tier 1 (difficulty < 3)**: Trivial — solve directly with baseline capability. No additional skills needed. Proceed to env_step.
   - **Tier 2 (difficulty 3–5)**: Moderate — load `verify-before-submit` before submitting. Consider `problem-solving-init` if the problem involves multiple steps or sub-problems.
   - **Tier 3 (difficulty > 5)**: Hard — load both `problem-solving-init` and `verify-before-submit`. Decompose before executing, verify before committing.

3. **Explicitly log the triage decision**: Before moving to the decide phase, state the difficulty tier and which skills will be loaded. This prevents implicit skipping and creates an auditable decision trace.

## Decision Rules

| Difficulty | Skills to Load | Verification Required |
|------------|---------------|----------------------|
| < 3        | None          | Optional             |
| 3–5        | verify-before-submit | Yes            |
| > 5        | problem-solving-init, verify-before-submit | Yes |

## Anti-Patterns to Avoid

- **Reflexive skip**: Solving without triage just because a problem "looks easy" — this is the most common failure mode on borderline-difficulty problems.
- **Over-loading on trivial problems**: Loading problem-solving-init for difficulty < 3 wastes tool calls and adds no value.
- **Skipping verification on moderate problems**: Tier 2 problems are where verification matters most — easy enough to attempt quickly, hard enough to make mistakes.

## Output

After triage, produce a one-line assessment:
```
TRIAGE: difficulty=[value], tier=[1|2|3], skills_to_load=[list]
```
This assessment becomes the input for the decide phase's skill-loading actions.