# SWE-Bench baseline launchers

Five SWE-Bench launcher scripts, one per evolve baseline. All five share a
common pre-flight (manifest + Docker image check), parallel SWE-Bench
rollout helper, episode cache, and final-val pipeline through
`fewshots_repro/run_fewshots_benchmark.py`.

| Script | Baseline | Train | On-the-fly val | Final val | Est. runtime (10 workers, 15 min/task) |
|---|---|---:|---:|---:|---:|
| `run_baseline_fewshots.sh`  | Few-shots (static)  | —                       | val_mini=10 sanity | val=50 | **~1.5 h** |
| `run_baseline_textgrad.sh`  | TextGrad            | 100 ep, batch=5, steps=20 | val_mini=10 every step | val=50 | **~11.5 h** |
| `run_baseline_evoprompt.sh` | EvoPrompt-DE        | (1+T)*N*K = 100 ep      | val_mini=10 per slot | val=50 | **~7.25 h** |
| `run_baseline_reflexion.sh` | Reflexion           | —                       | (per-task trial loop) | val=50, trial=3 | **~4 h** |
| `run_baseline_gepa.sh`      | GEPA (halved)       | 50 ep, mmc=80           | val_mini=10        | val=50 | **~22 h** |

GEPA is halved (train 100→50, max_metric_calls 200→80) because its
optimizer core uses an in-process executor that is unsafe with the SWE-Bench
singleton; without the halving the run would exceed 24 h.

## Conventions shared by all 5 scripts

* **Pool routing** uses `SWEBENCH_TRAIN_POOL=train` and `SWEBENCH_EVAL_POOL`
  set to `val_mini` (on-the-fly) or `val` (final). The relevant Python
  runner reads those env vars through `SWEBenchAdapter._pool_map`.
* **Run directory layout**

  ```
  <output_dir>/<RUN_NAME>/
  ├── episode_cache/                  # shared across stages, resume key
  │   └── swebench/<pool>/ep0001_p<sha>.json ...
  ├── stage1_<train_or_main>/
  │   ├── logs/run.log
  │   ├── results.json
  │   ├── status.json                 # textgrad only
  │   ├── best_prompt.txt
  │   └── episodes/
  └── stage2_final_val/               # uniform across baselines
      ├── logs/run.log
      ├── results.json
      └── episodes/
  ```

* **Episode cache** keyed by `(benchmark, pool, episode_index, sha256(prompt+max_turns))`.
  Re-running any script re-uses cached results; this is the canonical
  resume mechanism. Delete `episode_cache/` to force a fresh run.
* **Parallelism** is opt-in per baseline via `--*-max-workers` flags; the
  scripts default them to `${BAL_MAX_WORKERS:-10}`. SWE-Bench safety:
  every worker is a separate process with its own Docker session and its
  own `_LAST_SUBMISSIONS` / `_eval_cache` module dicts; container names
  embed a uuid so cross-process collisions are nil. The atexit container
  cleanup is suppressed in subprocess workers (only the parent runs it).
* **Logs** are tee'd to `<run_dir>/<stage>/logs/run.log` so a failed run
  leaves a complete stdout trail.
* **Final val** always uses the unified `fewshots_repro` runner with
  `--fewshots-file <best_prompt.txt>`; this guarantees identical
  `results.json` schema and identical eval semantics for cross-baseline
  comparison tables.

## Common environment variables

| Variable | Default | Purpose |
|---|---|---|
| `BAL_MAX_WORKERS` | `10` | Default parallelism level used by all baselines. |
| `MAX_TURNS` | `100` | Per-episode tool-call budget for the agent loop. |
| `SEED` | `42` | Seeds prompts/perturbations + adapter caches. |
| `MODEL_ID` | from `.env` | LLM used for the agent rollouts. |
| `SWEBENCH_OFFLINE` | `1` | Skip HuggingFace network calls. |
| `ALLOW_MISSING_IMAGES` | `0` | Skip the interactive prompt when images are missing. |

Per-baseline knobs are documented in the header comment of each script.

## Resume

Every script is resume-friendly out of the box:

```bash
RUN_NAME=textgrad_my_experiment bash run_baseline_textgrad.sh
# ... interrupted at step 8/20 ...
RUN_NAME=textgrad_my_experiment bash run_baseline_textgrad.sh
# Resumes by re-using episode_cache; the runner replays the optimizer
# loop but skips already-cached rollouts so the next un-cached episode
# is the one that actually executes.
```

Reflexion additionally writes per-episode JSON snapshots under
`episodes/episode_NNN.json`, and on resume skips those eps entirely
(no need to re-run the trial loop).

## Smoke test before launching

```bash
# Validate parallel + cache helper (no Docker needed):
python /tmp/smoke_baseline_pipeline.py
python /tmp/smoke_parallel_pipeline.py

# Validate every baseline runner imports + parses args:
for f in fewshots textgrad evoprompt reflexion gepa; do
  python ${f}_repro/run_${f}_benchmark.py --benchmark swebench --help \
    > /dev/null && echo "OK: ${f}" || echo "FAIL: ${f}"
done
```
