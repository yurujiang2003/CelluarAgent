---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

## Purpose
After initial observation, systematically assess problem difficulty to determine whether additional skills should be loaded or the problem can be solved directly. This ensures skill-loading decisions are principled rather than incidental, and that verification skills are activated when error risk is non-trivial.

## When to Activate
Invoke this skill immediately after env_observe retrieves the problem statement, before any solution attempt. This is the default sense-phase routing step for every problem.

## Protocol

### Step 1: Extract Problem Features
Identify the following from the problem statement:
- **Domain**: arithmetic, algebra, geometry, combinatorics, logic, etc.
- **Operation count**: How many distinct reasoning steps are required?
- **Conceptual depth**: Does the problem require multi-step reasoning, domain-specific knowledge, or non-obvious transformations?
- **Ambiguity**: Is the problem statement clear or could it be misinterpreted?

### Step 2: Assign Difficulty Tier
Based on the features above, classify the problem into one of three tiers:

| Tier | Criteria | Difficulty Range |
|------|----------|-----------------|
| **Trivial** | Single-step, familiar operation, no ambiguity, obvious answer path | ≤ 2 |
| **Moderate** | Multi-step but straightforward, or single-step with conceptual depth | 3–4 |
| **Hard** | Multi-step with conceptual depth, domain-specific knowledge required, or ambiguous wording | ≥ 5 |

### Step 3: Route Based on Tier

- **Trivial (≤ 2)**: Proceed directly to solution. No additional skill loading needed. Skip problem-solving-init and verify-before-submit. The overhead exceeds the error risk.
  
- **Moderate (3–4)**: Load `problem-solving-init` to decompose the problem and plan a solution sequence. Load `verify-before-submit` to catch computation or reasoning errors before submission. Error risk is real but manageable with structured approach.
  
- **Hard (≥ 5)**: Load `problem-solving-init` and `verify-before-submit`. Plan explicit verification checkpoints between sub-tasks. Re-observe the problem statement after forming initial model to catch misread details. Allocate extra turns for iteration.

### Step 4: Confirm and Proceed
After routing decision:
- For Trivial: State briefly "Difficulty triage: trivial tier, solving directly" and proceed to env_step.
- For Moderate/Hard: State "Difficulty triage: [tier] tier, loading [skills]" and load the designated skills before continuing.

## Decision Logging
Briefly note the triage outcome in your reasoning. This creates an audit trail that enables post-hoc evaluation of whether triage accuracy correlates with episode outcomes, supporting future skill evolution.

## Anti-Patterns to Avoid
- **Over-triaging trivial problems**: Do not load skills for problems that are clearly single-step arithmetic or basic recall. This wastes turns.
- **Under-triaging hard problems**: Do not attempt to solve multi-step problems without structure. The risk of compounding errors justifies the overhead.
- **Skipping triage entirely**: Even on easy problems, a brief triage assessment confirms the decision is principled. The cost is one sentence of reasoning.

## Evidence Basis
Developed from 5 consecutive episodes (156–160) where difficulty-1.5 problems were solved correctly without skill loading, but all reflections flagged uncertainty about whether the agent's skill-loading omission was principled or incidental. The consistent counterfactual suggestion across episodes was to formalize difficulty assessment as a routing mechanism.