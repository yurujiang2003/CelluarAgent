<!--
====================================================================
Few-Shot Examples — CLWebBench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every CLWebBench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE THE
AGENT SEES IT. Use comments freely for human-facing instructions.

GUIDELINES
- Add 3–6 worked tasks covering different env types in the eval pool
  (shopping, ...). Match the env you actually evaluate against.
- Each example should show the requested action JSON exactly in the
  format the agent must submit (strict JSON, no commentary).
- Highlight the schema fields the env expects so the agent learns the
  required state keys.

EXAMPLE SHAPE (delete when filling in real ones)

  ## Example N — env=<name>
  Task description: ...
  Required state keys: ...
  Final action JSON:
  {"action": "...", "args": { ... }}

When you finish filling in real examples, REMOVE the
__FILL_ME_IN__ sentinel below. The runner refuses to start
while that sentinel is present.
====================================================================
-->

__FILL_ME_IN__
