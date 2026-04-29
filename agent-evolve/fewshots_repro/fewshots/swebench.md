<!--
====================================================================
Few-Shot Examples — SWE-Bench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every SWE-Bench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE THE
AGENT SEES IT. Use comments freely for human-facing instructions.

GUIDELINES
- Add 2–4 worked instances spanning the kinds of repos in the eval
  pool (django, sympy, scikit-learn, matplotlib, astropy, ...).
- Each example should walk through:
    1. env_reset(task="swebench", instance_id="...", subset=..., split=...)
    2. localizing the bug (rg / grep / cat / pytest -x)
    3. the minimal patch (`env_step(command="...")` with cat <<EOF /
       sed / patch -p1)
    4. env_step(command="submit") with the final `git diff HEAD`
- Emphasise the narrowest viable patch and evidence-driven fixes
  (failing test → patch → re-run failing test).

EXAMPLE SHAPE (delete when filling in real ones)

  ## Example N — repo/instance_id
  Problem statement (1–2 lines summarising the bug)
  Diagnosis trace (key tool calls, no full output)
  Final patch (compact diff, files changed)
  Verification: which test was failing, which is now passing

When you finish filling in real examples, REMOVE the
__FILL_ME_IN__ sentinel below. The runner refuses to start
while that sentinel is present.
====================================================================
-->

__FILL_ME_IN__
