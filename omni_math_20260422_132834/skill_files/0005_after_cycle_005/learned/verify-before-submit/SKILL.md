---
name: verify-before-submit
layer: learned
phase: value
---

# Verify Before Submit

## When to Load
Load this skill when you are about to submit a final answer (env_step) and any of these conditions hold:
- The problem difficulty is moderate or higher (difficulty > 2.0)
- The solution required multi-step reasoning or non-trivial computation
- You are uncertain about any intermediate step
- The problem involves constraints that could be violated (e.g., domain restrictions, boundary conditions)

For trivial single-step problems (difficulty ≤ 1.5) with high confidence, verification is optional to avoid unnecessary overhead.

## Verification Protocol

1. **Recompute Key Steps**: Re-derive the critical computation along an independent path. If you added fractions, verify by converting to decimals or cross-multiplying.

2. **Check Constraints**: Verify that the answer satisfies all stated conditions:
   - Does the answer make the original equation true? (Substitute back)
   - Is the answer in the required format? (Simplified fraction, integer, decimal, etc.)
   - Are there domain restrictions? (e.g., denominator ≠ 0, positive values only)

3. **Plausibility Check**: Does the answer pass a sanity check?
   - Is the magnitude reasonable given the inputs?
   - Does the sign make sense?
   - For fraction problems, is the result between the expected bounds?

4. **Confidence Calibration**: Rate your confidence in the answer:
   - **High** (>0.9): Verification passed with no ambiguities → submit.
   - **Medium** (0.6–0.9): Verification partially passed or minor doubt remains → consider one more check or alternative approach before submitting.
   - **Low** (<0.6): Verification revealed inconsistency or major uncertainty → re-examine the problem before submitting.

## Output Format
After verification, briefly note:
- Verification method used (recompute / substitution / plausibility)
- Result: PASSED / FAILED / PARTIAL
- Confidence level: HIGH / MEDIUM / LOW

Then proceed with submission if PASSED/HIGH or PARTIAL/MEDIUM+.