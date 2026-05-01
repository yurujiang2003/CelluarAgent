# SWE-Bench baseline launchers

Five SWE-Bench launcher scripts, one per evolve baseline. All five share a
common pre-flight (manifest + Docker image check), parallel SWE-Bench
rollout helper, episode cache, and final-test pipeline through
`fewshots_repro/run_fewshots_benchmark.py`.

## Pools used

We use a deterministic 15 / 35 partition of the 50-instance SWE-Bench Lite
val pool (seed 12345):

| Pool name     | File                                       | Size | Role |
|---------------|--------------------------------------------|-----:|------|
| `val_small15` | `val_instances_seed12345_n15.jsonl`        | 15   | Small / on-the-fly validation (prompt selection) |
| `val_test35`  | `val_instances_seed12345_n35.jsonl`        | 35   | Final reported number ("test") |
| `train`       | `train_instances.jsonl`                    | 200  | Baseline training pool (we use the first 100 by default) |

Scripts default `SMALL_VAL_POOL=val_small15` (15 ep) and
`FINAL_VAL_POOL=val_test35` (35 ep). To override, set the env vars before
launch.

## Per-baseline summary (15 workers, ~15 min/SWE-Bench task)

| Script | Baseline | Train | Small val | Final test | Est. runtime |
|---|---|---:|---:|---:|---:|
| `run_baseline_fewshots.sh`  | Few-shots (static)  | —                       | val_small15=15 sanity | val_test35=35 | **~1.0 h** |
| `run_baseline_textgrad.sh`  | TextGrad            | 100 ep, batch=5, steps=20 | val_small15=15 every step | val_test35=35 | **~10.75 h** |
| `run_baseline_evoprompt.sh` | EvoPrompt-DE        | (1+T)*N*K = 100 ep      | val_small15=15 per slot | val_test35=35 | **~6.75 h** |
| `run_baseline_reflexion.sh` | Reflexion           | —                       | (per-task trial loop) | val_test35=35, trial=3 | **~2.5 h** |
| `run_baseline_gepa.sh`      | GEPA (halved)       | 50 ep, mmc=80           | val_small15=15        | val_test35=35 | **~21.25 h** |

GEPA is halved (train 100→50, max_metric_calls 200→80) because its
optimizer core uses an in-process executor that is unsafe with the SWE-Bench
singleton; without halving the run would exceed 24 h. Increasing
`BAL_MAX_WORKERS` does not speed up GEPA's core (it stays at 1) — only the
wrapper-level baseline / optimized / final evals benefit.

## Output layout

All baselines now write under one consolidated tree, controlled by
`BASELINE_OUTPUT_ROOT` (default `${REPO_ROOT}/baseline_runs`):

```
baseline_runs/
├── fewshots/
│   └── <RUN_NAME>/
│       ├── logs/launcher.log              ← shell driver lines
│       ├── episode_cache/<bench>/<pool>/   ← shared resume key (see below)
│       ├── stage1_small_val/
│       │   ├── logs/run.log               ← Python stdout+stderr (full)
│       │   ├── results.json
│       │   └── episodes/
│       └── stage2_final_val/
│           ├── logs/run.log
│           ├── results.json
│           └── episodes/
├── textgrad/<RUN_NAME>/...
├── evoprompt/<RUN_NAME>/...
├── reflexion/<RUN_NAME>/...
└── gepa/<RUN_NAME>/...
```

Each Python invocation has its own `logs/run.log`. The terminal shows a
filtered "progress pulse" — per-episode result lines, optimizer step
banners, stage banners, errors, and final summary — while the full Python
stdout / stderr is mirrored to the per-stage log file via `tee`.

* `BAL_QUIET=1` — silence terminal entirely (only `bal_log` banner lines remain)
* `BAL_PROGRESS_RE='<regex>'` — override the progress filter (default is in
  `_common.sh::BAL_PROGRESS_RE_DEFAULT`)

## Resume + cache

Every script is resume-friendly out of the box. The episode cache is keyed
by `(benchmark, pool, episode_index, sha256(prompt + max_turns))` and lives
at `<RUN_DIR>/episode_cache/`. A failed rollout is **not** cached — the
helper builds a stub `EpisodeResult(score=0.0, _error=True)` so the rest of
the batch can finish and a re-run will retry only the failed episodes.

```bash
RUN_NAME=textgrad_my_exp bash run_baseline_textgrad.sh
# ... interrupted at step 8/20 ...
RUN_NAME=textgrad_my_exp bash run_baseline_textgrad.sh
# Resumes by re-using episode_cache; the optimizer loop runs but skips
# already-cached rollouts so the next un-cached episode is the one that
# actually executes.
```

Reflexion additionally writes per-episode JSON snapshots under
`episodes/episode_NNN.json`, and on resume skips those eps entirely
(no need to re-run the trial loop).

## Robustness

* **Network/API errors** — every LLM call has 3-attempt exponential backoff:
  - Agent loop:               `agent/llm_provider.py` (env: `LLM_RETRY_ATTEMPTS=3`, `LLM_RETRY_BASE_SLEEP=2.0`)
  - TextGrad backward engine: `tenacity` `@retry(stop_after_attempt(5))`
  - GEPA reflection LM:       same shape as agent loop (added in this round)
  - Reflexion / EvoPrompt:    LLM failures degrade gracefully (empty reflection, fallback to base prompt)
* **One-off rollout failures**: caught at the worker level, recorded as a
  `score=0.0` stub with `metrics["_error"]=True`, NOT cached, so a re-run
  retries only the failed episodes. The rest of the batch finishes.
* **Container leaks**: each `ProcessPoolExecutor` batch invokes
  `cleanup_orphan_swebench_containers()` after `executor.__exit__` joins
  the workers — mirrors the main framework's per-batch hygiene. The atexit
  cleanup is suppressed in subprocess workers (only the parent runs it).

## Common environment variables

| Variable | Default | Purpose |
|---|---|---|
| `BASELINE_OUTPUT_ROOT` | `${REPO_ROOT}/baseline_runs` | Where every baseline writes its `<BASELINE_NAME>/<RUN_NAME>/` tree. |
| `BAL_MAX_WORKERS` | `15` | Default parallelism level used by all baselines. |
| `BAL_QUIET` | `0` | Silence terminal output (full output still goes to the stage log). |
| `BAL_PROGRESS_RE` | (regex) | Override the terminal progress-line filter. |
| `MAX_TURNS` | `100` | Per-episode tool-call budget for the agent loop. |
| `SEED` | `42` | Seeds prompts/perturbations + adapter caches. |
| `MODEL_ID` | from `.env` | LLM used for the agent rollouts. |
| `SWEBENCH_OFFLINE` | `1` | Skip HuggingFace network calls. |
| `ALLOW_MISSING_IMAGES` | `0` | Skip the interactive prompt when images are missing. |
| `LLM_RETRY_ATTEMPTS` | `3` | Per-call retry budget shared by agent + GEPA reflection LM. |
| `LLM_RETRY_BASE_SLEEP` | `2.0` | Base sleep (seconds) between retries; doubles each attempt. |

Per-baseline knobs are documented in the header comment of each script.

## Dependencies

`requirements.txt` covers all baseline-required packages, including:

* Core LLM SDKs: `openai`, `anthropic`, `google-genai`
* Runtime: `python-dotenv`, `pyyaml`, `pandas`, `matplotlib`, `jupyter`,
  `datasets`, `huggingface_hub`, `socksio`
* SWE-Bench harness: `swebench`, `sympy==1.12`, `antlr4-python3-runtime==4.11.1`
* TextGrad baseline: `textgrad>=0.1.8`, `tenacity`, `platformdirs`
* GEPA baseline: `tqdm`, `cloudpickle` (the GEPA library itself lives at
  `../gepa` and is imported via `sys.path`; install editable with
  `pip install -e ../gepa` if you ever need to call its CLI directly)

## Smoke test before launching

```bash
# Pipeline correctness (no Docker, no network):
python /tmp/smoke_robust.py     # if you saved this from the repo conversation

# Or just verify imports + arg parsing for all 5 runners:
for f in fewshots textgrad evoprompt reflexion gepa; do
  python ${f}_repro/run_${f}_benchmark.py --benchmark swebench --help \
    > /dev/null && echo "OK: ${f}" || echo "FAIL: ${f}"
done

# Bash syntax for all launchers:
for sh in example/swebench/baselines/*.sh; do bash -n "$sh"; done && echo OK
```
