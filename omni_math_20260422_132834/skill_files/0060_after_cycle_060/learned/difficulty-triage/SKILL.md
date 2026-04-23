---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after env_observe to decide whether skill loading is warranted.

## When to Load
Always load this skill during the sense phase after reading the problem statement. It is the gatekeeper for all other learned skills.

## Protocol
1. After env_observe, examine the problem statement and any metadata (e.g., difficulty rating).
2. Classify difficulty:
   - **Easy (difficulty < 3):** Simple arithmetic, single-step reasoning, or familiar patterns. No additional skills needed. Proceed directly to solve.
   - **Medium/Hard (difficulty >= 3):** Multi-step reasoning, unfamiliar domains, or complex computations. Load `problem-solving-init` (decide phase) and `verify-before-submit` (value phase) before proceeding.
3. Record the triage decision explicitly in your reasoning before taking further action.
4. If difficulty metadata is unavailable, estimate based on: number of reasoning steps required, presence of multiple operations, unfamiliarity of domain, and likelihood of arithmetic error.

## Output
- Triage verdict: easy | medium-hard
- Skills to load (if any): list of downstream skills triggered by the verdict
- Brief justification for the classification

## Why This Matters
Without explicit triage, the agent defaults to skipping skill loading entirely — which works for trivial problems but causes failures on harder ones where structured decomposition and verification are critical. Triage ensures the agent only pays the overhead of skill loading when the problem demands it.