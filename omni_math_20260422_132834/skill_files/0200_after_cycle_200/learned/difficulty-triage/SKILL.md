---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Quickly classify problem difficulty from metadata and content to inform skill-loading decisions.

## When to Use
- At the start of every episode, immediately after env_reset/env_observe returns the problem statement and metadata.
- Before any reasoning or computation begins.

## Protocol

1. **Extract difficulty signal**: Read the `difficulty` field from problem metadata. If unavailable, estimate from problem content (number of concepts, presence of multi-step reasoning, etc.).

2. **Classify into tier**:
   - **Trivial** (difficulty < 2.0): Single-concept, single-step problems. No skill augmentation needed. Proceed directly to computation.
   - **Moderate** (2.0 <= difficulty < 3.0): May involve multiple steps or concepts. Load `verify-before-submit` before answering.
   - **Hard** (difficulty >= 3.0): Multi-step reasoning required. Load both `problem-solving-init` and `verify-before-submit`.

3. **Announce triage result**: State the difficulty tier and planned skill-loading in your next thought (e.g., "Triage: difficulty=1.5, tier=trivial, no skills needed" or "Triage: difficulty=3.5, tier=hard, loading problem-solving-init and verify-before-submit").

4. **Load recommended skills**: Based on the tier, load the indicated skills before proceeding to the decide/world-model phases.

## Output
- A clear triage classification (trivial / moderate / hard)
- A skill-loading plan appropriate to the tier
- This takes at most 1 thought step and should add negligible overhead

## Notes
- This skill exists to make skill-loading decisions explicit and calibrated rather than implicit. Skipping triage on easy problems is acceptable if the tier is obvious, but announcing the triage result ensures the decision is visible and auditable.
- If you are unsure about the difficulty, err on the side of loading verify-before-submit — the cost of a verification step is low, while the cost of an uncaught error is high.