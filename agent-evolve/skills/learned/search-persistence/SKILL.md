---
name: search-persistence
description: Enforces exhaustive search strategies before committing to an answer in information-retrieval tasks. Prevents premature termination when initial search results are noisy or incomplete.
phase: decide
tags: search, retrieval, verification
lineage: "Evolved from cycle 12 failure analysis — agent repeatedly committed to answers based on first search result, leading to low accuracy on noisy-retrieval benchmarks."
fitness: 0.73
---

## When to Use

Load this skill when:
- The task requires finding factual information through search or browsing.
- Initial search results appear noisy, conflicting, or incomplete.
- You feel tempted to commit to an answer after only one search query.

## Protocol

### 1. Term Expansion
Do not rely on a single search query. Before searching, brainstorm at least 3 query variations:
- The literal terms from the question.
- Synonyms or alternative phrasings.
- More specific sub-queries that target different aspects of the question.

### 2. Multi-Source Verification
Do not trust a single source. For any candidate answer:
- Find at least 2 independent sources that confirm it.
- If sources conflict, investigate the conflict rather than picking the majority.
- Prefer primary sources over secondary summaries.

### 3. Completeness Check
Before committing to a final answer, verify:
- Have you searched for disconfirming evidence (not just confirming)?
- Have you considered whether the question has temporal sensitivity (the answer may have changed over time)?
- Have you checked whether your answer actually addresses what was asked (not a related but different question)?

### 4. Confidence Gate
Only commit to an answer when:
- At least 2 independent sources agree.
- You have searched for and not found disconfirming evidence.
- Your answer directly addresses the specific question asked.

If these conditions are not met, perform one more round of search with different terms before falling back to your best available answer with an explicit uncertainty note.

## Anti-Patterns

- **First-result anchoring**: Treating the first search result as ground truth and searching only for confirmation.
- **Search fatigue**: Giving up after 2-3 queries when the answer is not immediately obvious. Information-retrieval tasks reward persistence.
- **Scope drift**: Searching for interesting tangential information instead of the specific answer needed.
