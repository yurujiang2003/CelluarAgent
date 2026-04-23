---
name: difficulty-triage
layer: learned
phase: sense
version: 2
created: 2025-01-01
evolution_log:
  - version: 2; populated empty skill with triage protocol based on recurring sense-phase gaps across episodes 111-115 where no explicit difficulty assessment was performed.
---

# Difficulty Triage

Quick assessment protocol for evaluating problem difficulty at the start of each episode and deciding which skills to load.

## When to Use

ALWAYS invoke this skill during the sense phase, immediately after env_reset, before any problem-solving begins. This ensures skill-loading decisions are explicit and deliberate rather than implicit.

## Protocol

### Step 1: Extract Difficulty Signal

After env_reset, examine the problem metadata and content for difficulty indicators:
- If a numeric difficulty score is provided (e.g., difficulty=1.5), use it directly.
- If no score is provided, estimate difficulty based on:
  - Number of distinct concepts or operations required
  - Whether multi-step reasoning is needed
  - Whether the problem involves unfamiliar domains or transformations
  - Length and complexity of the problem statement

### Step 2: Classify Difficulty Tier

| Tier | Difficulty Range | Classification |
|------|-----------------|----------------|
| 1 | 0.0 – 2.0 | Trivial — single-step, routine operation |
| 2 | 2.0 – 3.5 | Moderate — multi-step but straightforward |
| 3 | 3.5 – 5.5 | Hard — requires decomposition, strategy selection, or non-obvious reasoning |
| 4 | 5.5+ | Very Hard — multi-component, may require iterative refinement or creative approaches |

### Step 3: Load Recommended Skills

Based on the difficulty tier, load the following skills:

- **Tier 1 (Trivial):** No additional skills required. Proceed directly to computation. Skip verify-before-submit unless the operation is error-prone (e.g., sign errors, decimal precision).

- **Tier 2 (Moderate):** Load `verify-before-submit` at value phase. Consider `problem-solving-init` if the problem has 3+ steps or branching logic.

- **Tier 3 (Hard):** Load `problem-solving-init` at decide phase AND `verify-before-submit` at value phase. These problems require structured decomposition and pre-submission verification.

- **Tier 4 (Very Hard):** Load `problem-solving-init` at decide phase AND `verify-before-submit` at value phase. After initial solve attempt, re-assess: if errors occur, loop back through sense → world-model → decide with refined hypotheses.

### Step 4: Document Triage Decision

Briefly record the triage outcome before proceeding:
- Difficulty score or estimate
- Tier assigned
- Skills loaded (or explicitly note that none were needed for Tier 1)

This creates an auditable trail showing the skill-loading decision was deliberate rather than accidental.

## Anti-Patterns to Avoid

- **Loading skills on trivial problems:** Adding verify-before-submit or problem-solving-init to Tier-1 problems wastes tool calls and cognitive overhead with no accuracy benefit.
- **Skipping triage entirely:** Even on easy problems, performing triage builds the discipline needed when harder problems arrive. The cost is near-zero; the benefit compounds.
- **Over-relying on numeric difficulty alone:** If the difficulty score seems inconsistent with the problem's apparent complexity, trust your own assessment and adjust the tier accordingly.

## Notes

- This skill replaces the implicit 'no skills loaded' pattern observed in early episodes where difficulty assessment was absent.
- The tier thresholds are calibrated from experience with prealgebra/algebra benchmarks and may need adjustment as the task domain expands.
- If the problem type is unfamiliar and difficulty is hard to estimate, default to Tier 2 (load verify-before-submit) as a conservative choice.