---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Classify problem difficulty upon initial observation to determine whether additional skill loading is needed before solving.

## When to Load This Skill
Load this skill at the **sense** phase for EVERY problem, immediately after `env_observe`, before proceeding to reasoning or action.

## Protocol

### Step 1: Extract Problem Metadata
After `env_observe`, identify:
- **Domain**: What subject area (e.g., Prealgebra, Geometry, Number Theory)?
- **Difficulty**: Numerical difficulty rating if available, or estimate based on:
  - Number of concepts involved
  - Whether multi-step reasoning is required
  - Whether specialized knowledge is needed

### Step 2: Classify Difficulty Tier
| Tier | Difficulty Range | Strategy |
|------|-----------------|----------|
| **Easy** | difficulty ≤ 2 | Direct solve. No additional skills needed. |
| **Medium** | 2 < difficulty ≤ 4 | Load `problem-solving-init` before solving. |
| **Hard** | difficulty > 4 | Load `problem-solving-init` AND `verify-before-submit`. |

### Step 3: Act on Classification
- **Easy**: Proceed directly to `world-model` → `decide` → solve. Skip additional skill loading.
- **Medium**: Load `problem-solving-init` at decide phase. Follow its decomposition protocol before executing.
- **Hard**: Load `problem-solving-init` at decide phase AND `verify-before-submit` at value phase. Follow both protocols rigorously.

### Step 4: Record Decision
Explicitly state in reasoning: "Difficulty triage: [Easy/Medium/Hard] (difficulty=X, domain=Y). Skills to load: [none / problem-solving-init / problem-solving-init + verify-before-submit]."

## Rationale
Without systematic triage, the agent either:
- Skips skill loading on hard problems (risking errors from insufficient decomposition or verification), or
- Loads unnecessary skills on easy problems (adding cognitive overhead with no benefit)

This skill ensures a **principled, explicit** decision about skill loading rather than defaulting to no-skills by inertia.

## Anti-Patterns
- ❌ Skipping triage because the problem "looks easy" — always classify explicitly
- ❌ Loading all skills regardless of difficulty — wasteful on easy problems
- ❌ Loading no skills regardless of difficulty — risky on hard problems
- ❌ Performing triage but not acting on the result — classification must drive skill loading