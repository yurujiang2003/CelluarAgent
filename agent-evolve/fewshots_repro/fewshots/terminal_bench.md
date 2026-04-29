<!--
====================================================================
Few-Shot Examples — Terminal-Bench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every Terminal-Bench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE THE
AGENT SEES IT. Use comments freely for human-facing instructions.

GUIDELINES
- Add 2–4 worked terminal sessions covering common task shapes:
  inspecting a small repo, running tests, applying a minimal patch,
  and submitting.
- Show the actual env_step bash invocations the agent uses, not raw
  shell sessions on your laptop.
- Highlight the *submit* discipline: only submit after evidence the
  task is genuinely ready.

EXAMPLE SHAPE (delete when filling in real ones)

  ## Example N
  Task: ...
  env_step(command="ls -la"): ...
  env_step(command="..."): ...
  env_step(command="submit")

When you finish filling in real examples, REMOVE the
__FILL_ME_IN__ sentinel below. The runner refuses to start
while that sentinel is present.
====================================================================
-->

__FILL_ME_IN__
