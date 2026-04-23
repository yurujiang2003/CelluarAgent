---
name: problem-solving-init
layer: learned
phase: decide
---

# Problem-Solving Initialization Protocol

## MANDATORY TRIGGER
This skill MUST be loaded immediately after every `env_reset` call. No exceptions.
Failure to load this skill after env_reset has caused repeated episode failures where the agent
stalls after initialization with tool_call_count=1 and score=0.0.

## Purpose
Drives the agent through the full problem-solving workflow after env_reset.
Ensures the agent never stalls after initialization by enforcing the
env_observe → reason → env_step pipeline execution.

## When to Load
- **ALWAYS** load this skill immediately after `env_reset` returns successfully
- This is the FIRST and most critical skill to load at the start of any problem-solving episode
- Do NOT proceed to reasoning or answer submission without completing this protocol
- Loading this skill is not optional — it is the structural guardrail that prevents pipeline stalls

## Protocol Steps

### Step 1: Observe (MANDATORY)
After env_reset, immediately call `env_observe` to read the full problem statement.
- Never skip env_observe — problem metadata from env_reset alone is insufficient
- Parse the problem statement carefully, noting all constraints, variables, and requirements
- Identify the problem domain and estimated difficulty

### Step 2: Reason (MANDATORY)
Before any env_step call:
- Form an explicit mental model of the problem structure
- Identify the mathematical/logical relationships and required solution approach
- Document your reasoning chain step by step, even for simple problems
- For difficult problems (difficulty > 5), decompose into sub-problems before attempting a full solution

### Step 3: Verify (RECOMMENDED)
Before env_step submission:
- Load `verify-before-submit` skill for systematic answer validation
- Check arithmetic, logic, units, and edge cases
- Re-substitute your answer into the original problem to confirm correctness

### Step 4: Submit
- Call `env_step` with your verified answer
- Ensure the answer format matches what the problem expects

## Critical Warnings
- **NEVER** stop after env_reset without proceeding to env_observe
- **NEVER** submit an answer (env_step) without first observing the problem via env_observe
- **ALWAYS** complete the full pipeline: reset → observe → reason → (verify) → submit
- A single tool call episode (env_reset only, tool_call_count=1) is a critical failure mode — this skill exists to prevent it
- If you find yourself with no next action after env_reset, you have failed to load this skill

## Observed Failure Pattern (DO NOT REPEAT)
Recurring failure observed across multiple episodes: Agent calls env_reset then stops voluntarily
(max_turns_reached=False, tool_error_count=0). This produces score=0.0 with tool_call_count=1.
The agent never observes the problem, never reasons, and never submits an answer.
This skill is specifically designed to prevent this exact pattern.
If you have called env_reset and are reading this skill, proceed immediately to Step 1: Observe.