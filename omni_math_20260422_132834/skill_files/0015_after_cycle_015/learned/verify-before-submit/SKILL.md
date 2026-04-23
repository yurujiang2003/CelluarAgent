---
name: verify-before-submit
layer: learned
phase: value
triggers:
  - before any env_step that submits a final answer
  - after computing a solution but before committing it
conditions:
  - always applicable; mandatory for difficulty >= 2.0
  - recommended even for trivial problems to build verification discipline
---

# Verify Before Submit

## Purpose
Prevent incorrect submissions by performing a structured verification step before committing any answer via env_step.

## When to Load
Load this skill during the value phase, after you have computed an answer but before you call env_step to submit it. This skill should be loaded proactively as part of your standard solving workflow — do not wait for a low-confidence signal.

## Verification Protocol

### Step 1: Re-compute Independently
- Re-derive the answer using a different method or calculation path if possible.
- If only one method exists, re-execute the calculation step-by-step from scratch.

### Step 2: Sanity Check
- Does the answer have the correct sign, magnitude, and units?
- Is the answer in the expected form (integer, fraction, decimal)?
- Does the answer satisfy any constraints stated in the problem?
- Is the answer within a plausible range for the problem domain?

### Step 3: Plug Back In
- Substitute your answer back into the original problem statement.
- Verify that the original equation or condition holds true with your answer.
- If the problem involves multiple parts, check each part.

### Step 4: Confidence Assessment
- Rate your confidence: HIGH (>95%), MEDIUM (70-95%), LOW (<70%).
- If confidence is not HIGH, consider whether additional verification or a different approach is needed before submitting.

## Decision Rule
- All verification steps pass → submit with env_step.
- Any verification step fails → re-examine your solution; do not submit until the failure is resolved.
- Confidence is LOW → revisit the problem and reasoning before submitting.