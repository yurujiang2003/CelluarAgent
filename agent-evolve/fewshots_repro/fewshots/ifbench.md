<!--
====================================================================
Few-Shot Examples — IFBench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every IFBench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE
THE AGENT SEES IT. Use comments freely for human-facing notes.

EXAMPLES BELOW
- Three worked instances drawn from the train pool
  (`environment/tasks/ifbench/dataset/ifbench_train.jsonl`),
  spanning the three biggest constraint families:
    1. format / character-layout (`format:parentheses`)
    2. counting / lexical (`count:keywords_multiple`)
    3. surface-form (`format:emoji`)
- Each example walks: env_reset → env_observe → compose response →
  env_step → output the same response. The agent's job is to write
  the answer DIRECTLY (no preamble) so the verifier sees the exact
  characters it scores.

SELECTION CRITERIA
- Cover the three style groups so the model learns the discipline
  that "the verifier counts every character" is universal, not a
  per-instruction quirk.
- Total visible (non-comment) length kept under ~600 tokens.
====================================================================
-->

# IFBench worked examples

The IFBench verifier is a deterministic Python function for every
constraint named in `instruction_id_list`. It scores the EXACT bytes
you submit via `env_step(answer=...)` — extra preambles, code fences,
or markdown decoration count against you.

Imitate this rhythm:
1. `env_reset(task='ifbench', split=…, seed=…, limit=1)`.
2. `env_observe()` — read the prompt + the IDs that will be checked.
3. Compose ONE response that satisfies EVERY constraint stated in
   the prompt. Re-read the constraints; they are mechanical (exact
   word counts, specific keywords, character-level layout).
4. `env_step(answer=YOUR_RESPONSE)`.
5. Output ONLY YOUR_RESPONSE (no preamble, no closing remark).

---

## Example 1 — `format:parentheses`

Prompt (excerpt): "Nest parentheses (and [brackets {and braces}]) at
least 5 levels deep…"

Tool calls:
- `env_reset(task='ifbench', split='train', seed=0, shuffle=false, limit=1)`
- `env_observe()` returns `instruction_id_list=['format:parentheses']`.
- `env_step(answer="Here are five layers: (a (b [c {d (e) d} c] b) a). Done.")`

Why this works: the response contains a single matched group reaching
depth 5 ((a … a) → depth 1, (b…b) → 2, [c…c] → 3, {d…d} → 4, (e) → 5).
The verifier walks the string character-by-character and resets on
mismatched closers, so DON'T mix two nested groups across paragraphs.

Final output: `Here are five layers: (a (b [c {d (e) d} c] b) a). Done.`

---

## Example 2 — `count:keywords_multiple`

Prompt (excerpt): "…Include keyword K1 once, K2 twice, K3 three
times, K4 five times, and K5 seven times in your response."

Approach:
- The verifier counts case-INSENSITIVE word-boundary matches per
  keyword. Aim for the exact target counts; an extra match flips
  the constraint to fail.
- Compose paragraphs that thread the keywords naturally; you can
  use them as ordinary content words, in lists, or in headings.

Tool calls:
- `env_reset(...)`
- `env_observe()` returns `instruction_id_list=['count:keywords_multiple']`.
- `env_step(answer=<a single coherent passage with K1 once, K2
  twice, K3 thrice, K4 five times, K5 seven times>)`

Final output: the same passage. Keep it concise; long padding
text increases the chance of accidentally repeating a keyword.

---

## Example 3 — `format:emoji`

Prompt (excerpt): "Please use an emoji at the end of every
sentence."

Approach:
- A "sentence" is whatever NLTK's sentence tokenizer returns;
  conservative two-or-three sentences is easiest to verify.
- Place the emoji as the LAST character (after the period).
- Stick to common Unicode emojis (🌟 🔥 ✨ 🎉 ✅) — exotic glyphs
  may not register as emojis in `emoji.is_emoji`.

Tool calls:
- `env_reset(...)`
- `env_observe()` returns `instruction_id_list=['format:emoji']`.
- `env_step(answer="The plan launches Monday. 🚀 The team is ready
  to execute. ✅ We will report progress weekly. 📈")`

Final output: the same three-sentence string with each sentence
ending in an emoji.

---

## General reminders

- Output only the final response from `env_step`'s `answer=` field;
  do NOT add commentary lines before or after it.
- The verifier's "loose" mode tolerates one stripped preamble line
  and `*` decoration, but the strict mode does not — both are
  scored, and we want strict to also pass when possible.
- If a constraint sounds impossible (e.g. "alternate odd/even
  syllables"), spend most of the budget on the response itself
  rather than on extra observation calls; the prompt fully states
  the rule.
