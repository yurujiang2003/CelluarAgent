---
name: problem-solving-init
layer: learned
phase: decide
---

# Problem-Solving Initialization

## Purpose
Ensure the agent loads appropriate companion skills before beginning problem-solving. This skill acts as the coordination hub for the learned skill library — without it, no learned skills will be loaded regardless of their availability.

## Procedure

### Step 1: Load Difficulty Triage (Sense Phase)
Immediately after `env_reset`, load the `difficulty-triage` skill to:
- Extract problem metadata (difficulty score, domain, topic)
- Classify problem complexity (trivial: <2, moderate: 2-4, hard: >4)
- Determine which additional skills are needed based on complexity

**Even for seemingly easy problems, always load difficulty-triage.** Consistent triage builds reliable habits and catches deceptively complex problems.

### Step 2: Skill Loading Based on Triage Result
- **Trivial (difficulty < 2):** No additional problem-solving skills needed. Proceed directly.
- **Moderate (difficulty 2–4):** Consider loading domain-specific reasoning skills if available.
- **Hard (difficulty > 4):** Load all available relevant skills. Plan multi-step approach before executing.

### Step 3: Load Verify-Before-Submit (Value Phase)
Before submitting any answer via `env_step`, load the `verify-before-submit` skill to:
- Re-check the answer against the original problem statement
- Verify units, sign, and reasonableness
- Catch arithmetic or reasoning errors before they become permanent

**Always load verify-before-submit regardless of problem difficulty.** The cost of a wrong answer far exceeds the cost of a verification step.

## Anti-Patterns to Avoid
- **Skipping skill loading because a problem looks easy.** Appearance is unreliable; metadata and triage are systematic.
- **Submitting answers without verification.** Even confident answers can contain subtle errors.
- **Loading skills mid-episode reactively.** Load proactively at initialization to avoid wasted turns.

## Checklist
- [ ] `difficulty-triage` loaded after env_reset
- [ ] Triage result reviewed and additional skills loaded if indicated
- [ ] `verify-before-submit` loaded before first env_step submission