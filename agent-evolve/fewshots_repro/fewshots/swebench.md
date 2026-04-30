<!--
====================================================================
Few-Shot Examples — SWE-Bench

This file is loaded by `fewshots_repro/run_fewshots_benchmark.py` and
injected into the agent's system prompt for every SWE-Bench eval
episode.

EVERYTHING INSIDE HTML COMMENTS LIKE THIS BLOCK IS STRIPPED BEFORE THE
AGENT SEES IT. Use comments freely for human-facing notes.

EXAMPLES BELOW
- 3 worked instances drawn from the train pool
  (`environment/tasks/swebench/data/train_instances.jsonl`),
  spanning the three biggest repos (django/sympy/pytest = ~80% of train).
- Each one walks: env_reset → localize → minimal patch via
  `git apply <<EOF` → run only the FAIL_TO_PASS test → submit.
- All three use the SAME edit idiom (`git apply <<'EOF' ... EOF`) so
  the LLM has one canonical pattern to imitate; this matches the
  unified-diff shape the agent must ultimately emit at submit time.

SELECTION CRITERIA
- Patch ≤ 13 lines, single file, single FAIL_TO_PASS test → demos stay
  legible inside the prompt budget.
- Three distinct localization paths: failing test name, traceback,
  REPL repro.
- Three distinct fix shapes: add a missing else branch, tighten an
  isinstance guard, add a constructor kwarg.
- Total visible (non-comment) length is roughly ~900 tokens.

To regenerate / extend:
  python3 - <<'PY'
  import json, collections
  rows = [json.loads(l) for l in open("environment/tasks/swebench/data/train_instances.jsonl") if l.strip()]
  # …filter by patch length, FAIL_TO_PASS count, repo coverage…
  PY
====================================================================
-->

# SWE-Bench worked examples

The following three transcripts come from real SWE-Bench training instances.
Each one shows the **smallest viable** end-to-end fix loop for one bug.
Imitate this rhythm:
1. `env_reset(...)` → read problem statement.
2. Localize the offending file with `grep` / `cat` (or run the failing
   test once to get a traceback). Keep this phase short.
3. Apply a **narrow** patch with `git apply <<'EOF' ... EOF`.
4. Re-run **only** the FAIL_TO_PASS test(s) to confirm the fix.
5. `env_step(command='submit')`.

If you cannot localize within ~10 commands, run the failing test the
problem statement names — the traceback usually tells you the file.

---

## Example 1 — django/django (django__django-12113)

Problem: `admin_views.test_multidb` fails with a persistent test SQLite
database. SQLite's `test_db_signature` returns the same tuple for both
the default and `other` connections when the test DB is on disk, so the
two connections collide on one file.

Localize:
```text
env_step(command="grep -n 'test_db_signature' django/db/backends/sqlite3/creation.py")
env_step(command="sed -n '90,108p' django/db/backends/sqlite3/creation.py")
```
The in-memory branch appends to `sig` but the persistent branch
returns the bare `[NAME]` — that is exactly why two connections share
one signature.

Patch:
```text
env_step(command="cd /testbed && git apply <<'EOF'
diff --git a/django/db/backends/sqlite3/creation.py b/django/db/backends/sqlite3/creation.py
--- a/django/db/backends/sqlite3/creation.py
+++ b/django/db/backends/sqlite3/creation.py
@@ -98,4 +98,6 @@ def test_db_signature(self):
         sig = [self.connection.settings_dict['NAME']]
         if self.is_in_memory_db(test_database_name):
             sig.append(self.connection.alias)
+        else:
+            sig.append(test_database_name)
         return tuple(sig)
EOF")
```

Verify (only the failing test):
```text
env_step(command="cd /testbed && python tests/runtests.py backends.sqlite.test_creation.TestDbSignatureTests.test_custom_test_name -v 2")
```
Then `env_step(command='submit')`.

---

## Example 2 — pytest-dev/pytest (pytest-dev__pytest-11143)

Problem: pytest's assertion rewriter crashes when the first expression
of a file is a numeric literal — e.g. `123` at the top of a module.
The rewriter mistakes the `Constant` for a docstring and calls
`is_rewrite_disabled(doc)` where `doc` is an `int`, which then errors
on string operations.

Localize: the issue references `_pytest/assertion/rewrite.py` and the
`run` method that walks the AST looking for a docstring.
```text
env_step(command="grep -n 'expect_docstring' src/_pytest/assertion/rewrite.py")
env_step(command="sed -n '670,690p' src/_pytest/assertion/rewrite.py")
```
The check is `isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)` — it never asserts the constant is a `str`, so a leading
integer literal slips through.

Patch:
```text
env_step(command="cd /testbed && git apply <<'EOF'
diff --git a/src/_pytest/assertion/rewrite.py b/src/_pytest/assertion/rewrite.py
--- a/src/_pytest/assertion/rewrite.py
+++ b/src/_pytest/assertion/rewrite.py
@@ -676,6 +676,7 @@ def run(self, mod: ast.Module) -> None:
                 expect_docstring
                 and isinstance(item, ast.Expr)
                 and isinstance(item.value, ast.Constant)
+                and isinstance(item.value.value, str)
             ):
                 doc = item.value.value
                 if self.is_rewrite_disabled(doc):
EOF")
```

Verify:
```text
env_step(command="cd /testbed && python -m pytest -x testing/test_assertrewrite.py::TestIssue11140::test_constant_not_picked_as_module_docstring")
```
Then `env_step(command='submit')`.

---

## Example 3 — sympy/sympy (sympy__sympy-18621)

Problem: `BlockDiagMatrix(M)` with a single block can't be converted
back to a regular matrix — `.blocks` builds an `ImmutableDenseMatrix`
out of nested matrices, and the default `evaluate=True` path tries to
recurse into the inner Matrix and crashes.

Localize via REPL repro (fast for sympy):
```text
env_step(command="cd /testbed && python -c \"
import sympy
M = sympy.Matrix([[1,2],[3,4]])
D = sympy.BlockDiagMatrix(M)
print(sympy.Matrix(D))\"")
```
The traceback points at `sympy/matrices/expressions/blockmatrix.py`,
`BlockDiagMatrix.blocks`. Inspect it:
```text
env_step(command="sed -n '295,310p' sympy/matrices/expressions/blockmatrix.py")
```
`return ImmutableDenseMatrix(data)` triggers eager evaluation of the
nested matrix entries; the fix is to skip evaluation of the wrapper.

Patch:
```text
env_step(command="cd /testbed && git apply <<'EOF'
diff --git a/sympy/matrices/expressions/blockmatrix.py b/sympy/matrices/expressions/blockmatrix.py
--- a/sympy/matrices/expressions/blockmatrix.py
+++ b/sympy/matrices/expressions/blockmatrix.py
@@ -301,7 +301,7 @@ def blocks(self):
         data = [[mats[i] if i == j else ZeroMatrix(mats[i].rows, mats[j].cols)
                         for j in range(len(mats))]
                         for i in range(len(mats))]
-        return ImmutableDenseMatrix(data)
+        return ImmutableDenseMatrix(data, evaluate=False)
 
     @property
     def shape(self):
EOF")
```

Verify:
```text
env_step(command="cd /testbed && python -m pytest -x sympy/matrices/expressions/tests/test_blockmatrix.py::test_issue_18618")
```
Then `env_step(command='submit')`.

---

## Patterns to carry over

- **Patch idiom**: always `cd /testbed && git apply <<'EOF' ... EOF`
  with a real unified diff. It matches the exact format the harness
  will score at submit time and avoids quoting traps that `sed -i`
  hits with regex metacharacters.
- **One file, smallest hunk**: every example above touches one file
  with ≤ 6 changed lines. Resist refactors; resist "while I'm here"
  edits. They almost always break unrelated tests.
- **Verify only the failing test first**. Running the whole test suite
  burns minutes and rarely catches anything beyond what the
  FAIL_TO_PASS test already does. Run the broader suite only if the
  patch touches shared infrastructure (rare).
- **Submit promptly** once the FAIL_TO_PASS test passes — extra
  exploratory commands after that point only risk timeouts.
