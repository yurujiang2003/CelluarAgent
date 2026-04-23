---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

## Purpose
Quickly classify problem difficulty upon initial observation to determine whether skill loading and structured problem-solving are needed, or whether direct baseline execution suffices.

## When to Activate
Immediately after env_observe returns the problem statement and metadata. This skill should be loaded at the start of every episode during the sense phase.

## Protocol

1. **Read problem metadata**: Extract difficulty score, subject area, and problem type from env_observe output.
2. **Classify difficulty**:
   - **Low (difficulty < 2.0)**: Problem is trivially solvable with baseline capability. No additional skill loading needed. Proceed directly to computation and submission.
   - **Medium (2.0 ≤ difficulty < 3.0)**: Problem may require one or more intermediate reasoning steps. Consider loading verify-before-submit. Full decomposition is likely unnecessary but caution is warranted.
   - **High (difficulty ≥ 3.0)**: Problem requires structured decomposition. Load problem-solving-init for action planning and verify-before-submit for pre-submission checking.
3. **Record triage decision**: Briefly note the difficulty classification and skill-loading plan before proceeding. This makes the skill-loading decision deliberate and auditable rather than ad-hoc.

## Decision Output
- difficulty_class: low | medium | high
- skills_to_load: list of skill names recommended for this difficulty level
- confidence: how confident the triage classification is based on available information

## Benefits
- Prevents unnecessary skill-loading overhead on trivial problems
- Ensures structured problem-solving is triggered on hard problems
- Makes skill-loading decisions deliberate and systematic rather than implicit
- Provides auditable evidence that sense-phase triage was performed, resolving the recurring uncertainty about whether skill-loading decisions are intentional