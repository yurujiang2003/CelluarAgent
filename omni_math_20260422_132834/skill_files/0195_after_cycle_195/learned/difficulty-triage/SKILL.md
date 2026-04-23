---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty early in the sense phase to calibrate effort and conditionally trigger downstream skills.

## Protocol

1. **Observe metadata**: After env_observe(), extract problem type and difficulty rating from available metadata.
2. **Classify difficulty**:
   - **Trivial (difficulty < 2)**: Direct solve is appropriate. No additional skills needed.
   - **Moderate (2 <= difficulty < 3)**: Load verify-before-submit before committing the answer. Consider structured reasoning.
   - **Hard (difficulty >= 3)**: Load problem-solving-init for structured decomposition AND verify-before-submit for pre-submission checking.
3. **Record triage decision**: Briefly note the difficulty classification and which skills (if any) will be loaded as a result.
4. **Proceed**: Continue to world-model and decide phases with the triage outcome informing strategy.

## Decision Rules

| Difficulty Range | Skills to Load | Rationale |
|-----------------|----------------|-----------|
| < 2 | None | Baseline competency suffices; skill overhead is wasteful |
| 2 - 2.9 | verify-before-submit | Computation errors become likely; verification is cheap insurance |
| >= 3 | problem-solving-init, verify-before-submit | Multi-step reasoning and decomposition needed; verification essential |

## Notes

- If difficulty metadata is unavailable, estimate from problem structure (number of variables, operations, steps visible).
- When in doubt, round difficulty UP — the cost of over-preparing is lower than the cost of under-preparing.
- This skill is a gatekeeper: its output determines whether downstream learned skills activate.