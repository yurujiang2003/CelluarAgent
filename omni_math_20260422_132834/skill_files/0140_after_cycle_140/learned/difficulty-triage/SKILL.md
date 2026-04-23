---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation and determine the appropriate skill-loading strategy before proceeding to reasoning or action.

## When to Activate

Always activate during the sense phase, after env_observe returns the problem statement. This is the first decision gate after sensing.

## Triage Protocol

1. **Read the problem statement** and extract the difficulty score from the environment metadata.
2. **Classify difficulty** into one of three tiers:
   - **Low (difficulty < 3):** Straightforward single-step or simple multi-step problems. Core knowledge suffices.
   - **Medium (difficulty 3–5):** Multi-step reasoning, moderate algebraic manipulation, or multi-concept problems. Selective skill augmentation recommended.
   - **High (difficulty ≥ 5):** Complex multi-step problems requiring decomposition, strategy selection, and careful verification. Full skill pipeline recommended.

3. **Select skill-loading strategy based on tier:**
   - **Low:** Skip skill loading. Solve directly. Do NOT load verify-before-submit (overhead exceeds benefit).
   - **Medium:** Load `verify-before-submit` before answering. Consider `problem-solving-init` if the problem involves multiple sub-tasks.
   - **High:** Load both `problem-solving-init` and `verify-before-submit`. Use structured decomposition with verification checkpoints.

4. **Output a triage decision** in your reasoning before proceeding, stating the tier and which skills (if any) will be loaded.

## Decision Rationale

- Low-difficulty problems solved without skills in episodes 136–140 all achieved score=1.0 with 0 errors, confirming that skill loading on trivial problems adds no value.
- The recurring value-phase weakness across those episodes (no verification before submit) would become a real risk on medium/high problems. This triage ensures verification is engaged precisely when it matters.
- Explicit triage replaces the implicit skip that occurred in all observed episodes, making the skill-loading decision deliberate and auditable.

## Anti-Patterns to Avoid

- Do not load skills for low-difficulty problems — this wastes tool calls and adds no correctness benefit.
- Do not skip verification on medium/high problems — the marginal cost of one verification pass is far lower than the cost of a wrong answer.
- Do not treat difficulty as the only signal; if a low-difficulty problem feels ambiguous or unfamiliar, upgrade the tier conservatively.