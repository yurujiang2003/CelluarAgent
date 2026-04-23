---
name: difficulty-triage
layer: learned
phase: sense
version: 2
---

# Difficulty Triage

## Purpose
Rapidly assess problem difficulty from env_reset metadata and problem content to determine whether skill augmentation is needed and whether additional observation is required.

## When to Activate
Always invoke during the sense phase immediately after env_reset returns the problem statement and metadata.

## Protocol

### Step 1: Extract Difficulty Signal
- Read the `difficulty` field from env_reset response metadata.
- If no numeric difficulty is available, estimate from:
  - Number of distinct concepts referenced in the problem
  - Whether multi-step reasoning is required
  - Presence of combined operations (simultaneous equations, nested fractions, etc.)

### Step 2: Triage Classification
- **Low (difficulty < 3.0)**: Proceed directly to solution. Do NOT load additional skills. Skip env_observe if env_reset already returned complete problem text and metadata.
- **Medium (3.0 <= difficulty < 5.0)**: Load `problem-solving-init` skill. Call env_observe for full context if any information is missing from env_reset. Plan solution with verification checkpoints.
- **High (difficulty >= 5.0)**: Load both `problem-solving-init` and `verify-before-submit` skills. Call env_observe for thorough observation. Decompose problem before attempting solution.

### Step 3: Optimize Observation
- If env_reset response contains complete problem text, full metadata, and answer format, skip the redundant env_observe call.
- If env_reset response is partial or ambiguous, call env_observe to fill information gaps.

### Step 4: State Triage Result
- Explicitly record: difficulty level, triage category (low/medium/high), skills to load (if any), and whether env_observe is needed.
- This audit trail feeds into the decide and value phases.

## Output
A triage classification that determines:
1. Whether to load skills and which ones
2. Whether env_observe is needed
3. Expected solution complexity and approach