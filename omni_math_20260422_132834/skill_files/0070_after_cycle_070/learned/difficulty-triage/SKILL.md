---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty from metadata and problem structure to route the solving approach and determine which skills to load.

## When to Load

Load this skill at the start of every episode, immediately after env_observe retrieves the problem statement.

## Protocol

1. **Read difficulty metadata**: Extract the difficulty score from problem metadata if available.
2. **Structural assessment**: If no metadata difficulty exists, estimate difficulty by examining:
   - Number of reasoning steps required
   - Number of distinct concepts involved
   - Whether multi-step computation or transformation is needed
3. **Classify difficulty**:
   - **Trivial (difficulty < 2)**: Single-concept, single-step problems. Proceed directly to solving. No additional skills needed.
   - **Moderate (2 <= difficulty < 4)**: Multi-step or multi-concept problems. Load `problem-solving-init` skill for structured decomposition. Load `verify-before-submit` skill for pre-submission checking.
   - **Hard (difficulty >= 4)**: Complex multi-step reasoning requiring careful planning. Load `problem-solving-init` and `verify-before-submit`. Consider breaking into sub-problems.
4. **Output triage decision**: Explicitly state the difficulty classification and which skills will be loaded as a result. This creates a traceable decision record.

## Decision Table

| Difficulty | Skills to Load | Approach |
|-----------|---------------|----------|
| < 2 | None | Direct solve |
| 2 - 3.9 | problem-solving-init, verify-before-submit | Structured decomposition |
| >= 4 | problem-solving-init, verify-before-submit | Structured decomposition with sub-problem verification |

## Anti-Patterns
- Do NOT skip triage on seemingly easy problems — confirm triviality explicitly rather than assuming.
- Do NOT skip loading verify-before-submit on moderate/hard problems — the cost of one extra verification step is negligible compared to the cost of a wrong submission.