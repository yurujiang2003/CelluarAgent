---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Classify problem difficulty immediately after observing the problem statement, then trigger the appropriate skill-loading cascade based on the assessed difficulty level.

## When to Use

Always load this skill at the sense phase after env_observe() returns the problem. It is the gateway skill that determines whether additional learned skills are needed.

## Protocol

1. **Read the problem statement** retrieved by env_reset/env_observe.
2. **Assess difficulty** using the following heuristic scale:
   - **Trivial (difficulty < 2):** Single-step arithmetic or direct recall. No decomposition needed. Skip to direct execution.
   - **Easy (difficulty 2-3):** Multi-step but straightforward reasoning. Load `verify-before-submit` before answering.
   - **Moderate (difficulty 3-5):** Requires decomposition or multi-step reasoning chains. Load `problem-solving-init` AND `verify-before-submit`.
   - **Hard (difficulty > 5):** Complex, unfamiliar, or multi-domain. Load `problem-solving-init` AND `verify-before-submit`, and allocate extra turns for exploration.
3. **Load recommended skills** based on the assessed difficulty level before proceeding to the decide phase.
4. **Record the triage result** in your reasoning: state the assessed difficulty and which skills (if any) you are loading as a result.

## Decision Rules

- If difficulty metadata is provided by the environment, use it directly but verify against the problem content.
- If no difficulty metadata is available, estimate from problem features (number of concepts, presence of multiple operations, requirement for multi-step reasoning).
- Err on the side of loading `verify-before-submit` — its cost is minimal and its protective value is high.
- Never skip triage entirely. Even trivial problems benefit from the explicit classification step, which builds consistent habits for harder problems.

## Output

After triage, proceed with a clear difficulty classification and a list of skills to load (possibly empty for trivial problems). This classification drives all downstream skill-loading decisions.