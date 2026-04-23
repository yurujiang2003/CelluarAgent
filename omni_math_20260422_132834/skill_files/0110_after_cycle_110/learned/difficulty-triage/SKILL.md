---
name: difficulty-triage
layer: learned
phase: sense
created: 2025-01-01
evolution_log:
  - episode_range: [106, 110]
    trigger: "5 consecutive episodes flagged difficulty-triage as needed counterfactual; existing skill had empty description"
---

# Difficulty Triage

## Purpose
Systematically assess problem difficulty early in the sense phase to make an explicit, evidence-based decision about skill-loading investment. Avoids both over-engineering on trivial problems and under-preparation on hard ones.

## When to Activate
Always. This is a sense-phase gate that should be invoked immediately after env_observe returns the problem statement and metadata.

## Protocol

### Step 1: Extract Difficulty Signal
- Read the `difficulty` field from problem metadata (if available).
- If no metadata difficulty is provided, estimate difficulty from problem features:
  - Count distinct concepts/operations required.
  - Count reasoning steps needed (single-step vs. multi-step).
  - Identify whether verification is possible via back-substitution.

### Step 2: Classify Difficulty Tier
| Tier | Condition | Action |
|------|-----------|--------|
| Trivial | difficulty < 2 OR single-concept single-step | Proceed directly to computation. Load NO additional skills. |
| Easy | 2 ≤ difficulty < 3 OR multi-step but straightforward | Load `verify-before-submit` only. Skip `problem-solving-init`. |
| Moderate | 3 ≤ difficulty < 5 OR multi-concept with branching | Load `verify-before-submit` AND `problem-solving-init`. |
| Hard | difficulty ≥ 5 OR unfamiliar structure / proof required | Load `verify-before-submit` AND `problem-solving-init`. Plan explicit verification checkpoints. |

### Step 3: Emit Triage Decision
Before proceeding to the world-model phase, state:
- **Difficulty tier**: [Trivial / Easy / Moderate / Hard]
- **Skills to load**: [list]
- **Skills to skip**: [list]
- **Rationale**: one-sentence justification

This makes the implicit skip-decision explicit and auditable.

## Anti-Patterns to Avoid
- Do NOT load `problem-solving-init` on Trivial/Easy problems — the overhead of decomposition exceeds the problem complexity.
- Do NOT skip `verify-before-submit` on Moderate/Hard problems — unverified answers on multi-step reasoning are the primary failure mode.
- Do NOT treat low difficulty as proof of no capability gaps — trivial success is not diagnostic of deeper competence.

## Calibration Notes
- The difficulty thresholds (2, 3, 5) are initial estimates derived from episode evidence at difficulties 1.5 only. Adjust thresholds as harder episodes are observed.
- If the agent consistently succeeds on tier N without loaded skills, consider raising the threshold for that tier.
- If the agent fails on tier N despite loaded skills, consider lowering the threshold or adding tier-specific skills.