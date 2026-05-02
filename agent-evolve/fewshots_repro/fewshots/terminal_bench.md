<!--
====================================================================
Few-Shot Examples — Terminal-Bench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every Terminal-Bench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE THE
AGENT SEES IT. Use comments freely for human-facing notes.

EXAMPLES BELOW
- 3 worked tasks drawn from the train pool
  (`environment/tasks/terminal_bench/data/train_instances.jsonl`).
- Each one walks: inspect the task → minimal change → verify with
  the task's own runner → submit. The exact verifier varies by task,
  but the rhythm is the same.
- Three distinct task shapes are covered: write a new file, recover
  state with a CLI tool, run a compute pipeline.

SELECTION CRITERIA
- ≤ ~10 commands per example, ≤ 280 tokens of visible markdown each.
- One canonical bash idiom per shape: `echo > file`, `git reflog`,
  `pip install` + `cat > script.py <<'EOF'`. Avoid magic-number
  parsing or one-off hacks the LLM might over-fit to.
- Inspect commands only read files the agent has at runtime
  (working-dir contents, any README the task ships). The original
  task.yaml and solution.sh are verifier-side and are NOT mounted in
  the agent container — never reference them.
- Total visible (non-comment) length is roughly ~700 tokens.

DESIGN RATIONALE (for paper write-up)

The 3 examples are not a 1-to-1 cover of every TB-2 task shape (88
tasks include build/compile, ML training, algorithmic, forensics,
DB-recovery, and more). They were chosen to teach 3 composable
primitives that, together, span the action space the agent uses on
*any* TB task:

  P1 — write a file              demonstrated by hello-world (Ex 1)
  P2 — discover/manipulate state demonstrated by fix-git    (Ex 2)
       via a domain CLI tool
  P3 — install + script + write  demonstrated by
       output                    count-dataset-tokens       (Ex 3)

Mapping from un-demonstrated TB-2 shapes to the primitives:

  build/compile       → P1 (edit Makefile/CMakeLists) + P3 (deps + run)
  ML / training       → P3 directly
  algorithmic coding  → P1 (write solution.<ext>) + task-shipped tests
  forensics / reverse → P2 (right CLI: strings/objdump/file/xxd) + P1
                          (write answer file)
  DB-recovery / SQL   → P2 (sqlite3 .recover, pg_dump, etc.)
  network / HTTP      → P3 (requests / curl + python script)

This mirrors swebench.md's approach: 3 instances explicitly cover
~80% of the train repos, but the ``Patterns to carry over`` summary
does the work of generalising; the LLM is expected to compose the
primitives, not pattern-match a worked example by name.

Budget rationale: visible body is held to ~700 tokens (~25% under
swebench's ~900) because TB tasks tend to ship more in-container
state (READMEs, scaffolding) that consumes context at runtime. A 4th
example was considered (build-cython-ext, gpt2-codegolf) and dropped
to keep the system prompt lean; adding it would push the file past
~1400 tokens and crowd out per-episode rollout context.

PRIMITIVE COVERAGE AUDIT (TB-2 test pool, 88 tasks)

Each task's `instruction` was labelled by primitive(s); 0/88 fall
outside the {P1, P2, P3} abstraction. Distribution: P1-only 32,
P1+P3 30, P3-only 11, P2+P1 8, P2-only 3, P1+P2 3, P2+P3 1. Per-
primitive incidence (any combination): P1 73/88 (83%), P3 42/88
(48%), P2 15/88 (17%). The skew toward P1 reflects that most TB
tasks ask the agent to author a file the verifier checks; P2
(forensics / git / sqlite / openssl / binary inspection) is a
genuine minority shape. Note: this label table is **not consumed**
by the runner — `run_fewshots_benchmark.py` injects the same body
at every episode. The audit only verifies that the 3-primitive
prompt construction is exhaustive over the eval pool.
====================================================================
-->

# Terminal-Bench worked examples

The following three transcripts come from real Terminal-Bench training
tasks. Each one shows the **smallest viable** end-to-end loop. Imitate
this rhythm:

1. The instruction returned by `env_reset` already states the exact
   output path, expected format, and any verifier command. Re-read it
   before exploring; one `ls` is usually enough beyond that.
2. Make the minimal change the task asks for — write one file,
   run one CLI recovery, or execute one short script.
3. Verify with the task's own checker (or by inspecting the produced
   output file) before submitting.
4. `env_step(command='submit')` as soon as the verify step shows the
   expected result.

If you cannot localize within ~5 commands, re-read the original
`env_reset` instruction — most TB tasks pin the exact output path or
the exact verifier command in the first paragraph.

---

## Example 1 — hello-world

Problem: Create `/app/hello.txt` containing the exact text
`Hello, world!` followed by a newline.

Localize:
```text
env_step(command="ls /app")
```
The directory is empty; the task pins the output path so no further
inspection is needed.

Implement:
```text
env_step(command="echo 'Hello, world!' > /app/hello.txt")
```

Verify:
```text
env_step(command="cd /app && cat hello.txt")
```
Then `env_step(command='submit')`.

---

## Example 2 — fix-git

Problem: Personal-site commits were made but got lost after a
checkout switched back to master. The lost commits are still in the
reflog and must be brought back onto master.

Localize:
```text
env_step(command="git status")
env_step(command="git reflog | head -10")
```
The reflog shows a `Move to Stanford` commit that is not reachable
from master.

Recover (find the lost commit by keyword, then merge it in — no
hard-coded reflog index):
```text
env_step(command="git reflog | grep -i stanford")
env_step(command="git merge -m 'Recover Stanford work' <hash-from-grep>")
```

Verify:
```text
env_step(command="git log --oneline master | head -5")
```
Then `env_step(command='submit')`.

---

## Example 3 — count-dataset-tokens

Problem: Count the total deepseek tokens across the science domain of
`open-thoughts/OpenThoughts-114k` using the `Qwen2.5-1.5B-Instruct`
tokenizer, and write the integer to `/app/answer.txt`.

Localize: the `env_reset` instruction already names the dataset, the
domain filter, the tokenizer, and the output path; no further
exploration is needed before coding.

Implement (separate the dependency install from the script run):
```text
env_step(command="pip install -q datasets transformers")
env_step(command="cat > /app/count.py <<'EOF'
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', trust_remote_code=True)
ds = load_dataset('open-thoughts/OpenThoughts-114k', 'metadata', split='train')
ds = ds.filter(lambda x: x['domain'] in ['chemistry', 'biology', 'physics'])
total = sum(len(tok.encode(x['deepseek_reasoning'])) + len(tok.encode(x['deepseek_solution'])) for x in ds)
open('/app/answer.txt', 'w').write(str(total))
EOF")
env_step(command="python /app/count.py")
```

Verify:
```text
env_step(command="cat /app/answer.txt")
```
Then `env_step(command='submit')`.

---

## Patterns to carry over

- **Re-read the instruction first**. The `env_reset` response already
  pins the exact output path, expected file format, and (often) the
  verifier command. Re-reading it saves five exploratory commands.
- **One canonical idiom per write**. New file → `echo > path` for a
  single line, or `cat > path <<'EOF' ... EOF` for a multi-line
  script. Avoid `sed -i` for new content; avoid editor wrappers.
- **Install separately from running**. Put `pip install` (or
  `apt-get`) in its own `env_step`. Never embed package installs
  inside a Python script — pip is a shell command.
- **Verify with the task's own checker**, not your own. The task
  ships either a test suite, a runner, or a sentinel file path —
  use whatever it provides. A passing checker is the only signal
  that earns a `submit`.
- **Submit promptly** once verify shows the expected result. Extra
  exploratory commands after that point only burn turn budget and
  risk timeouts on heavier tasks.
