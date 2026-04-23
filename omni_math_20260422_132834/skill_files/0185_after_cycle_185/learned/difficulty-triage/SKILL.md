---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after env_reset to calibrate the rest of the episode strategy.

## When to Activate
Load this skill at the very start of the sense phase, before any other skill-loading decisions.

## Protocol

1. **Read problem metadata from env_reset output**: Extract difficulty level, domain, and source.
2. **Classify difficulty tier**:
   - **Trivial (difficulty < 2.0)**: Simple arithmetic, single-step logic. Skip skill loading entirely. Skip env_observe if env_reset already provided the full problem statement. Proceed directly to solve and submit.
   - **Moderate (2.0 ≤ difficulty < 3.5)**: Multi-step reasoning required. Load verify-before-submit at value phase. Consider problem-solving-init if decomposition is needed.
   - **Hard (difficulty ≥ 3.5)**: Complex reasoning, multiple sub-problems, or unfamiliar domains. Load both problem-solving-init (decide) and verify-before-submit (value). Allow extra tool calls for exploration.
3. **Skip redundant env_observe**: If env_reset returned the complete problem statement, do not call env_observe again — use the saved turn budget for reasoning or verification on harder problems.
4. **Record triage decision**: Briefly note the difficulty tier and planned skill-loading strategy so downstream phases can reference it.

## Benefits
- Eliminates redundant tool calls on trivial problems (saves turn budget).
- Ensures appropriate skill investment on harder problems where structured reasoning and verification matter.
- Establishes a consistent sense-phase habit that scales across difficulty levels.