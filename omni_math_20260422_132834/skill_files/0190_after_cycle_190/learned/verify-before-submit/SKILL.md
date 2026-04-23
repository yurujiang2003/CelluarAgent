---
name: verify-before-submit
layer: learned
phase: value
description: Pre-submission verification protocol that checks answer correctness before committing via env_step. Performs back-substitution, sanity checks, and re-reading of the problem statement to catch reasoning or computation errors before they become final.
triggers:
  - Before any env_step call that submits a final answer
  - When problem difficulty > 2.0
  - After computing a solution but before calling env_step
---

# Verify Before Submit

## Purpose
Catch computational or reasoning errors before they become irreversible by performing systematic verification of your answer.

## Protocol

### Step 1: Re-read the Problem
- Restate the original question in your own words
- Confirm your answer addresses exactly what was asked (correct variable, correct units, correct format)

### Step 2: Back-Substitution
- Substitute your answer back into the original problem constraints
- Verify the equation or condition holds true with your answer inserted
- Example: if solving 1/6 + 1/3 = 1/x and you got x=2, verify 1/6 + 1/3 = 1/2

### Step 3: Sanity Check
- Is the answer in the expected domain? (positive, integer, within plausible range)
- Is the magnitude reasonable given the problem context?
- Does the answer make logical sense?

### Step 4: Alternative Method (for difficulty > 3)
- If feasible, solve using a different approach and confirm both methods agree
- This catches systematic errors that back-substitution alone may miss

## When to Skip
- Difficulty < 1.5 AND answer is trivially obvious from a single mental step
- Skipping saves overhead on trivial problems where error probability is negligible

## Loading Instructions
Load this skill after computing a solution and before calling env_step with your final answer. This is the last checkpoint before commitment.