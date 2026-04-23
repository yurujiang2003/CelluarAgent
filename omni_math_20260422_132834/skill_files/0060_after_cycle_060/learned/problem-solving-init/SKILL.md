---
name: problem-solving-init
layer: learned
phase: decide
description: Structured problem-solving initialization protocol for non-trivial problems (difficulty >= 3). After sense-phase triage, decomposes the problem into sub-tasks, identifies the reasoning chain needed, selects strategies, and plans an action sequence with verification checkpoints before execution begins.
---

# Problem-Solving Init

## When to Activate
Load this skill when difficulty-triage classifies a problem as non-trivial (difficulty >= 3) or when the problem structure requires multi-step reasoning beyond direct computation.

## Protocol

### Step 1: Problem Decomposition
- Break the problem into independent sub-problems
- Identify dependencies between sub-problems (which must be solved first)
- Determine the critical path through the sub-problems

### Step 2: Strategy Selection
- For each sub-problem, identify the relevant approach:
  - **Direct computation**: single-step arithmetic or algebra
  - **Working backwards**: from desired answer to given information
  - **Case analysis**: enumerating and checking possibilities
  - **Pattern recognition**: identifying recurring structures or symmetries
  - **Estimation + refinement**: approximate then verify precisely

### Step 3: Action Plan
- Sequence sub-problem solutions in dependency order
- Identify checkpoints where intermediate results can be verified
- Determine expected answer format (integer, fraction, decimal, expression)
- Set a retry budget: if a sub-problem fails after 3 attempts, re-evaluate the strategy

### Step 4: Execute and Monitor
- Execute planned steps in order
- After each checkpoint, verify the intermediate result is plausible
- If a step fails, backtrack to the last checkpoint and try an alternative strategy
- Before final submission, apply verify-before-submit protocol

## Anti-Patterns to Avoid
- Starting computation before understanding full problem structure
- Fixating on a single strategy when it is not working
- Skipping verification checkpoints on harder problems
- Assuming the first sub-problem is the hardest — sometimes the setup is easy but the final step is tricky
- Re-reading the problem only at the end; re-read at each checkpoint instead