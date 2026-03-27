---
name: stepgame-systematic-observation
layer: learned
phase: sense
description: Systematic observation methodology for StepGame spatial reasoning tasks. Guides structured parsing of positional relationships (above, below, left, right, and combinations) from story text to build accurate mental models before answering.
---

## Purpose
This skill provides a structured approach to observing and extracting spatial relationships in StepGame problems. It transforms raw story text into a clear set of positional facts that can be used for reasoning and decision-making.

## When to Load
Load this skill during the **sense** phase when:
- The task involves StepGame or similar spatial reasoning problems
- You need to parse stories describing positional relationships between agents
- The story contains phrases like "above", "below", "left of", "right of", or combinations (e.g., "above and to the left")
- You want to ensure systematic observation before building world models

## Methodology

### 1. Initial Scan
- Read the entire story once to identify all agent names and positional keywords
- Note the question being asked about specific agent relationships

### 2. Relationship Extraction
For each sentence describing positional relationships:
- Identify the subject agent (the one whose position is being described)
- Identify the reference agent (the one used as a reference point)
- Extract the directional relationship(s) using this mapping:
  - "above" → vertical: above
  - "below" → vertical: below  
  - "to the left of" / "left of" → horizontal: left
  - "to the right of" / "right of" → horizontal: right
  - Combinations like "above and to the left" → both vertical and horizontal components

### 3. Fact List Creation
Create a structured list of extracted facts in this format:
```
[Agent1] [relationship] [Agent2]
```
Example: "L is positioned above H and to the left" becomes:
- L vertical: above H
- L horizontal: left H

### 4. Cross-Reference with Options
- Review the available answer options
- Map extracted relationships to option labels:
  - "above" + "left" → "upper-left"
  - "above" + "right" → "upper-right"
  - "below" + "left" → "lower-left"
  - "below" + "right" → "lower-right"
  - "above" alone → "above"
  - "below" alone → "below"
  - etc.

### 5. Verification Check
- Ensure all relationships mentioned in the story are accounted for
- Verify that the question asks about a relationship you've extracted
- If multiple relationships exist for the same agent pair, note any potential conflicts

## Expected Benefits
- **Reduced errors**: Systematic parsing minimizes misinterpretation of spatial phrases
- **Better preparation**: Clear fact list provides solid foundation for world modeling
- **Skill discipline**: Establishes habit of loading appropriate skills for task types
- **Generalization**: Methodology works for both simple (1-hop) and complex (multi-hop) StepGame problems

## Common Pitfalls to Avoid
- Don't skip this skill for "simple" cases – practice builds discipline
- Don't confuse subject and reference agents (A is above B means A is above B, not B is above A)
- Don't ignore combined relationships ("above and to the left" has two components)
- Don't proceed to world modeling until observation is complete

## Integration with Other Skills
This skill complements:
- **world-model** skills: Use extracted facts to build mental models
- **decide** skills: Use verified relationships to select correct answers
- **cognitive sense**: This implements the systematic observation methodology for the StepGame domain