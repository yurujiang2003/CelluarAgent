---
name: difficulty-triage
layer: learned
phase: sense
---

# Difficulty Triage

Pre-computation assessment protocol for classifying problem difficulty and determining whether skill loading is warranted before reasoning begins.

## When to Activate

Always activate during the sense phase after receiving the problem statement, before any reasoning or action planning.

## Triage Protocol

1. **Read the problem statement completely.** Extract the domain, operation type, and number of reasoning steps required.
2. **Estimate difficulty (1-5 scale):**
   - **1-2 (Trivial):** Single-step arithmetic, direct lookup, obvious answer. No additional skill loading needed. Proceed directly to computation and submission.
   - **3 (Moderate):** Multi-step reasoning, requires decomposition or intermediate verification. Load `problem-solving-init` for structured decomposition and `verify-before-submit` for pre-submission checking.
   - **4-5 (Hard):** Complex multi-step reasoning, unfamiliar domain, or high error-risk computation. Load `problem-solving-init`, `verify-before-submit`, and consider breaking the problem into sub-problems with individual verification checkpoints.
3. **Check for traps:** Re-read the problem for common pitfalls (unit mismatches, misread operators, hidden constraints). If any trap is suspected, increase difficulty estimate by 1.
4. **Output triage decision:** State estimated difficulty, domain, and which skills (if any) to load. This creates an explicit commitment that can be verified post-episode.

## Decision Rules

| Estimated Difficulty | Skills to Load | Verification Required |
|---------------------|----------------|----------------------|
| 1-2 | None | No |
| 3 | problem-solving-init, verify-before-submit | Yes |
| 4-5 | problem-solving-init, verify-before-submit | Yes (multiple checkpoints) |

## Anti-Patterns to Avoid

- **Skipping triage on "easy-looking" problems:** Some problems appear trivial but contain hidden complexity. Always perform at least a quick scan.
- **Over-loading skills on trivial problems:** If triage confirms difficulty ≤ 2, loading skills adds overhead without benefit. Trust the triage.
- **Under-loading on moderate problems:** Difficulty ≥ 3 warrants structured decomposition and verification. Skipping these on moderately difficult problems is the most common failure mode observed.