---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Assess problem difficulty immediately after observation to determine whether specialized skill loading is needed before attempting a solution.

## When to Use
After env_observe returns the problem statement, before any solution attempt. Always execute triage regardless of apparent simplicity.

## Protocol

1. **Read the problem statement** from the env_observe output.
2. **Estimate difficulty** on a 1–5 scale:
   - **1–2 (trivial):** Single-step arithmetic, direct lookup, obvious answers. No decomposition needed.
   - **3 (moderate):** Multi-step reasoning required; benefits from structured decomposition and strategy selection.
   - **4–5 (hard):** Complex multi-domain or multi-constraint problems requiring full structured problem-solving with verification.
3. **Route based on difficulty:**
   - Difficulty < 3: Proceed directly with env_step. No additional skill loading required.
   - Difficulty >= 3: Load `problem-solving-init` skill before proceeding.
   - Difficulty >= 4: Also load `verify-before-submit` for post-solution checking.
4. **State the triage result explicitly** in your reasoning: "Difficulty: [N], Route: [direct | structured], Skills to load: [none | problem-solving-init | problem-solving-init + verify-before-submit]"

## Decision Table

| Difficulty | Route | Skills to Load |
|------------|-------|---------------|
| 1–2 | direct | none |
| 3 | structured | problem-solving-init |
| 4–5 | structured+verify | problem-solving-init, verify-before-submit |

## Output
A difficulty rating and routing decision that determines whether to load additional skills or solve directly. This triage prevents both under-preparation on hard problems and unnecessary overhead on trivial ones.