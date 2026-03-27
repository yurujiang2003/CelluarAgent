---
name: search-persistence
layer: learned
phase: decide
tags: [verification, systematic-reasoning, discipline]
created: 2024-03-15
last_modified: 2024-11-06
version: 2.0
author: evolution-engine
---

# Search Persistence Skill

## Purpose
Enforces systematic verification and exhaustive reasoning strategies before committing to an answer. Prevents premature conclusion when initial reasoning appears sufficient but may miss edge cases or alternative interpretations. Builds discipline in skill application for both simple and complex tasks.

## When to Load
Load this skill when:
- You need to verify an answer against available evidence
- The task involves reasoning, relation extraction, or pattern matching
- You want to enforce methodological discipline even for seemingly straightforward cases
- Multiple options or interpretations could exist
- The task belongs to domains like spatial reasoning, logical deduction, or information verification

## Methodology
1. **Explicit Verification Loop**: Before finalizing any answer, systematically check each plausible option or interpretation against all available evidence.
2. **Edge Case Consideration**: Actively consider boundary conditions, ambiguous phrasing, or alternative readings of the problem statement.
3. **Process Documentation**: Note your verification steps to maintain transparency and allow for error detection.
4. **Confidence Calibration**: Adjust confidence based on thoroughness of verification, not just initial plausibility.

## Implementation
```python
def apply_search_persistence(task_context, current_hypothesis):
    """Enforces exhaustive verification before answer commitment."""
    
    # 1. Identify all plausible answers/interpretations
    plausible_options = generate_plausible_options(task_context)
    
    # 2. Systematically verify each against evidence
    verification_results = []
    for option in plausible_options:
        consistency_score = verify_against_evidence(option, task_context)
        verification_results.append({
            'option': option,
            'score': consistency_score,
            'evidence_matches': extract_matching_evidence(option, task_context)
        })
    
    # 3. Select best option with documented reasoning
    best_option = select_best_verified_option(verification_results)
    
    # 4. Check for close alternatives that might indicate ambiguity
    close_alternatives = identify_close_alternatives(verification_results)
    
    return {
        'final_answer': best_option,
        'verification_report': verification_results,
        'close_alternatives': close_alternatives,
        'confidence': calculate_verification_confidence(verification_results)
    }
```

## Expected Benefits
- **Improved Robustness**: Catches edge cases and ambiguous interpretations that quick reasoning might miss
- **Skill Application Discipline**: Builds consistent habit of loading and applying skills even for simple tasks
- **Process Transparency**: Creates verifiable reasoning trails that can be reviewed and improved
- **Confidence Calibration**: Bases confidence on systematic verification rather than intuition

## Common Pitfalls to Avoid
- **Over-verification**: Don't spend excessive time on trivial verifications; balance thoroughness with efficiency
- **Mechanical Application**: Adapt verification depth to task complexity; simple tasks need lighter verification
- **Skill Non-application**: The biggest risk is not loading this skill when it could provide value; default to loading it when uncertain

## Evolution Evidence
- Multiple reflections show agent succeeds on simple tasks without loading skills, but identifies 'misapplied_skill' gap in decide phase
- Skill rated '4-weak' due to non-application, not due to ineffectiveness when applied
- Counterfactuals suggest loading this skill would build better methodological discipline for complex tasks
- Current description too narrowly focused on 'information-retrieval' and 'exhaustive search', limiting applicability to spatial reasoning and verification tasks