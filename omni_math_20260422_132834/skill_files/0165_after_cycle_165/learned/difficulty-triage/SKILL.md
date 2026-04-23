---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Quick assessment protocol invoked at the **sense** phase to classify problem difficulty and determine whether skill augmentation is needed before proceeding.

## When to Load
Always load this skill during the sense phase after observing the problem statement.

## Protocol

1. **Read the problem statement** from env_reset/env_observe output.

2. **Estimate difficulty** on a 1–5 scale:
   - **1–2 (Trivial):** Single-step arithmetic, basic recall, straightforward lookup. Baseline reasoning suffices.
   - **3 (Moderate):** Multi-step reasoning, moderate algebra, requires decomposition or strategy selection.
   - **4–5 (Hard):** Complex multi-step, unfamiliar domains, high risk of reasoning errors, requires verification.

3. **Select augmentation tier based on difficulty:**
   - **Difficulty < 3:** No additional skills needed. Proceed directly to solve with baseline reasoning. Skip skill-loading overhead.
   - **Difficulty >= 3:** Load `problem-solving-init` (decide phase) to decompose the problem and plan an action sequence with verification checkpoints.
   - **Difficulty >= 3:** Also load `verify-before-submit` (value phase) to catch computation or reasoning errors before committing the answer.

4. **Record the triage decision** briefly in your reasoning (e.g., "Difficulty triage: 1.5 → trivial, no augmentation needed" or "Difficulty triage: 3.5 → moderate-hard, loading problem-solving-init + verify-before-submit").

## Decision Logic Summary

| Difficulty | Skills to Load | Notes |
|---|---|---|
| < 3 | None | Baseline reasoning sufficient |
| 3–4 | problem-solving-init, verify-before-submit | Structured decomposition + verification |
| >= 4 | problem-solving-init, verify-before-submit | Mandatory verification, careful decomposition |

## Principles
- **Explicit over implicit:** Always state the triage outcome, even for trivial problems. This makes the decision auditable and prevents accidental skill-skip on harder problems.
- **Conservative bias:** If difficulty is ambiguous, round up. It is cheaper to load verification unnecessarily than to skip it on a problem that needs it.
- **Low overhead:** Triage itself should take < 1 step. The goal is fast classification, not deep analysis.