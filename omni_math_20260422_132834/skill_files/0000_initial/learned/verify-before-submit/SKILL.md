---
name: verify-before-submit
layer: learned
phase: value
triggers:
  - problem_difficulty >= 3.0
  - multi_step_computation_required
  - answer_involves_fraction_arithmetic_algebra_or_logic_chains
  - any_uncertainty_about_computation_accuracy
---

# Verify Before Submit

## When to Load This Skill

Load this skill BEFORE submitting your final answer via env_step when ANY of these conditions hold:
1. Problem difficulty is 3.0 or higher
2. The solution required 2+ computational steps (not trivial single-step)
3. The answer involves fractions, algebra, sign handling, or multi-step logic
4. You have any doubt about the correctness of your computed answer

For trivial single-step problems (difficulty < 3.0), loading is optional but builds good habits.

## Verification Protocol

Once loaded, execute these checks BEFORE calling env_step with your answer:

### Step 1: Re-read the Problem
- Re-state the problem in your own words
- Confirm you are solving for the correct variable/quantity
- Check: did you miss any constraints or conditions?

### Step 2: Re-derive Independently
- Re-compute the answer using a different method or order of operations if possible
- If only one method exists, retrace each arithmetic step explicitly
- Compare the re-derived answer with your original answer

### Step 3: Sanity Check
- Plug your answer back into the original problem statement
- Verify it satisfies all given equations/conditions
- Check for sign errors, off-by-one errors, and inverted fractions

### Step 4: Submit
- Only after all checks pass, call env_step with the verified answer
- If any check fails, re-solve before submitting

## Rationale

Pre-submission verification catches preventable errors in computation and logic. The cost is 1-2 extra tool calls; the benefit is avoiding wrong answers on problems where mental arithmetic alone is unreliable. Episodes show that skipping verification is harmless on trivial problems (difficulty ~1.5) but creates risk on harder multi-step problems where the same lack of discipline would cause unforced errors.