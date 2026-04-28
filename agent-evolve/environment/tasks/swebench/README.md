# SWE-Bench Task Environment

SWE-Bench integration for agent-evolve. Each episode runs inside a per-instance **Docker container** with the target repository pre-cloned at `/testbed`. The agent fixes a GitHub issue by running bash commands, then submits a `git diff` patch. After submission, the patch is evaluated by the official SWE-Bench harness to determine if the fix is correct.

## Architecture

```
environment/tasks/swebench/
├── __init__.py          # register() — hooks into TaskEnvironmentRegistry
├── env.py               # SWEBenchEnvironment (reset/step/observe/cleanup)
├── docker_utils.py      # DockerSession (start/exec/cleanup) + image name resolution
├── evaluator.py         # Single-instance harness evaluation + artifact persistence
├── tool_library.py      # LLM tool schemas (env_reset, env_step, env_observe)
├── runtime.py           # resolve_swebench() → RuntimeTaskHandler
├── artifacts/           # (runtime) patches, eval results, harness reports per instance
└── README.md            # This file
```

### Data flow

```
main.py  --task swebench
  │
  ├─ resolve_runtime_task("swebench")
  │     └─ runtime.py::resolve_swebench  →  RuntimeTaskHandler
  │          ├─ build_episode_task(ep)    →  loads HF dataset, picks instance[ep-1], builds prompt
  │          ├─ extract_outcome(trace)    →  runs harness → 1.0 resolved / 0.1 has patch / 0.0 none
  │          └─ build_evidence(trace)     →  structured test results for reflection
  │
  ├─ EnvironmentRuntime(active_task="swebench")
  │     └─ tool_defs  →  COMMON_TOOL_DEFS + [env_reset, env_step, env_observe]
  │
  └─ AgentLoop.run(prompt)
        ├─ LLM calls env_reset(task="swebench", instance_id="...", subset="lite")
        │     └─ env.py::reset  →  docker run -d swebench/image sleep 2h
        │                         →  returns {problem_statement, instance_id, repo, ...}
        │
        ├─ LLM calls env_step(command="...")  (repeated)
        │     └─ env.py::step  →  docker exec ... bash -c "..."
        │                       →  returns {output, returncode, done: false}
        │
        └─ LLM calls env_step(command="submit")
              └─ env.py::_submit  →  docker exec ... bash -c "git diff HEAD"
              │                    →  patch saved to artifacts/<instance_id>/patch.diff
              │                    →  returns {submission: "diff ...", done: true}
              │                    →  container cleaned up
              │
              └─ evaluator.py  →  runs swebench.harness.run_evaluation
                                →  saves eval_result.json + harness reports
                                →  returns resolved / not-resolved
```

## Prerequisites

Before running SWE-Bench experiments:

1. **Install dependencies** (if not already done):

   ```bash
   cd agent-evolve
   pip install -r requirements.txt
   ```

   This installs `datasets` (HuggingFace) and `swebench` (official harness).

2. **Docker** must be installed and the daemon running. Verify with:

   ```bash
   docker info
   ```

3. **Architecture**: SWE-Bench eval images are **x86_64**. On Apple Silicon, Docker Desktop with Rosetta emulation is required (enable in Docker Desktop > Settings > General > "Use Rosetta").

4. **Disk space**: Each eval image is 1-3 GB. For 100 sampled instances, expect ~150-200 GB total (Docker deduplicates shared base layers). Docker stores images in `/var/lib/docker/` by default (configurable via Docker daemon `data-root`).

SWE-Bench datasets and Docker images are public -- no additional API keys beyond your LLM provider.

**HuggingFace / proxy:** `huggingface_hub` uses `httpx`. Use a full URL: `export https_proxy=http://127.0.0.1:7890` (not bare `127.0.0.1:7890`). If your tool sets `socks://127.0.0.1:7890`, that scheme is **not** valid for `httpx` — use `socks5h://127.0.0.1:7890` and install SOCKS support: `pip install 'httpx[socks]'` (pulls in `socksio`). The preparation script rewrites `socks://` → `socks5h://` and bare `host:port` → `http://...` when possible.

## Quick Start (Offline Mode -- Recommended)

The recommended workflow pre-downloads the dataset and Docker images so that
training runs require **zero network access**.

```bash
# Step 1: Download from HuggingFace and sample train + test (defaults: lite/dev, 100+100, disjoint)
cd agent-evolve
python environment/tasks/swebench/scripts/prepare_swebench_dataset.py

# Equivalent explicit form:
# python environment/tasks/swebench/scripts/prepare_swebench_dataset.py \
#     --train-subset lite --train-split dev --train-sample-size 100 \
#     --test-subset lite --test-split dev --test-sample-size 100

# Step 2: Pre-pull all Docker images for train ∪ test instances
python environment/tasks/swebench/scripts/pull_swebench_images.py \
    --dataset-path environment/tasks/swebench/data/

# (Optional) Also pre-build evaluation harness images:
python environment/tasks/swebench/scripts/pull_swebench_images.py \
    --dataset-path environment/tasks/swebench/data/ \
    --prepare-eval-images

# Step 3: Run (auto-detects local dataset and enables offline mode)
bash example/run_swebench_train.sh

# Or run with parallel episodes (5 at a time, matching evolve_every):
bash example/run_swebench_train_parallel.sh
```

This writes `train_instances.jsonl`, `test_instances.jsonl`, and `manifest.json`. When **train and test use the same** `(subset, split)`, one random permutation splits the pool so **IDs never overlap** (e.g. 100 + 100 from Lite requires at least 200 instances in that split). When they use **different** sources, each side is sampled independently.

The launch script auto-detects `environment/tasks/swebench/data/train_instances.jsonl`
and sets `SWEBENCH_OFFLINE=1` + `SWEBENCH_LOCAL_DATASET` automatically. Runtime episodes still read **train** only unless you add separate tooling for `test_instances.jsonl`.

### Pull script features

- **Resume support**: interrupted pulls resume from where they left off (progress saved in `pull_progress.json`)
- **Parallel pulls**: `--workers 4` for concurrent downloads
- **Retry with backoff**: configurable `--retries` and `--timeout`

## Quick Start (Online Mode)

For one-off experiments without pre-downloading, the original online mode still
works. The dataset is fetched from HuggingFace and Docker images are pulled
on demand.

```bash
cd agent-evolve

# Use the convenience script:
SWEBENCH_OFFLINE=0 bash example/run_swebench_train.sh

# Override parameters via environment variables:
EPISODES=3 EVOLVE_EVERY=3 SWEBENCH_OFFLINE=0 bash example/run_swebench_train.sh

# Use a different subset or split:
SWEBENCH_SUBSET=verified SWEBENCH_SPLIT=test SWEBENCH_OFFLINE=0 bash example/run_swebench_train.sh
```

Or call `main.py` directly (`--parallel-episodes N` enables the parallel
runner with live dashboard, JSON checkpoint, and orphan-container cleanup):

```bash
# Single episode (no evolve)
python main.py --task swebench

# With evolve, parallel batches of 5 episodes per cycle
python main.py --evolve --task swebench --episodes 5 --evolve-every 5 \
    -e my_swebench_exp --max-turns 200 --parallel-episodes 5

# Specify subset via task string
python main.py --task "swebench:verified"
```

## Scoring

After the agent submits a patch, the SWE-Bench harness evaluates it by applying the patch and running the repository's test suite. The outcome score sent to reflection:

| Situation | Score | Meaning |
|-----------|-------|---------|
| No patch submitted (or empty) | **0.0** | Agent did not produce a fix |
| Patch submitted, harness tests fail | **0.1** | Agent attempted a fix but it didn't pass |
| Patch submitted, harness tests pass | **1.0** | Issue resolved |

The reflection also receives structured test evidence:

```
swebench_patch_lines=14
swebench_files_changed=['src/module/file.py']
swebench_resolved=False
swebench_patch_applied=True
swebench_tests_still_failing=['test/test_module.py::test_the_fix']
```

Set `SWEBENCH_EVALUATE=0` to disable harness evaluation (falls back to patch-exists heuristic, score is always 0.0 or 0.1).

## Configuration (Environment Variables)

| Variable | Default | Description |
|----------|---------|-------------|
| `SWEBENCH_LOCAL_DATASET` | *(unset)* | Path to directory with `train_instances.jsonl` (and optional `test_instances.jsonl` for your own eval workflows). When set, skips HuggingFace download for the agent runtime. |
| `SWEBENCH_OFFLINE` | `0` | Set to `1` to disable all Docker pulls (error if image missing locally). |
| `SWEBENCH_SUBSET` | `lite` | Dataset subset: `full`, `verified`, `lite`, `_test`, etc. |
| `SWEBENCH_SPLIT` | `dev` | Dataset split |
| `SWEBENCH_TIMEOUT` | `60` | Per-command timeout in seconds |
| `SWEBENCH_CONTAINER_TIMEOUT` | `2h` | Max container lifetime (passed to `sleep`) |
| `SWEBENCH_DOCKER_EXECUTABLE` | `docker` | Path to Docker CLI binary |
| `SWEBENCH_EVALUATE` | `1` | Set to `0` to skip harness evaluation |
| `SWEBENCH_EVAL_TIMEOUT` | `900` | Harness evaluation timeout in seconds |
| `SWEBENCH_EVAL_CACHE_LEVEL` | `instance` | Harness `--cache_level` (none/base/env/instance). `instance` caches all images. |
| `SWEBENCH_ARTIFACTS_DIR` | `(this package)/artifacts/` | Override artifact output directory |
## Available Subsets

| Short name | HuggingFace dataset | Instances | Notes |
|------------|-------------------|-----------|-------|
| `lite` | `princeton-nlp/SWE-Bench_Lite` | ~300 | Default, good for experiments |
| `verified` | `princeton-nlp/SWE-Bench_Verified` | ~500 | Human-verified instances |
| `full` | `princeton-nlp/SWE-Bench` | ~2000+ | Full benchmark |
| `_test` | `klieret/swe-bench-dummy-test-dataset` | ~5 | Tiny dummy set for debugging |

## Artifacts

After each episode with a submitted patch, artifacts are saved to `artifacts/<instance_id>/`:

```
artifacts/sqlfluff__sqlfluff-1625/
├── patch.diff               # Full git diff
├── preds.jsonl              # Prediction file sent to harness
├── eval_result.json         # {resolved, detail, test_summary, harness_output}
├── harness_output.txt       # Raw harness stdout+stderr
└── harness_reports/         # Harness JSON reports (including report.json with test details)
```

## Design Notes

### Evolution uses probation mode

Each SWE-Bench episode takes minutes (Docker startup + agent interaction + harness evaluation). The evolve engine cannot quickly run a validation set for keep/revert decisions. `build_validation_tasks` returns `None`, so the engine uses **probation mode** -- skill changes are kept without A/B testing. Evolution direction is guided by the SWDV attribution in reflections.

### Episode-to-instance mapping

In an evolve run with N episodes, each episode gets a different instance from the dataset: episode 1 gets instance[0], episode 2 gets instance[1], etc. The dataset order is deterministic for a given subset+split.

### Offline vs online mode

In **offline mode** (`SWEBENCH_OFFLINE=1`), both the dataset and Docker images must be pre-downloaded.
The agent training loop makes zero network requests. If a required image is missing, a clear error
tells the user to run the preparation scripts.

In **online mode** (default when no local dataset exists), the dataset is fetched from HuggingFace
and Docker images are pulled on demand. The first `env_reset` for a given instance pulls the image
(~1-3 GB). Subsequent runs for the same instance reuse the cached image.

### Evaluation Docker images

The harness (`swebench.harness.run_evaluation`) uses its **own Docker build pipeline** (base -> env -> instance layers), separate from the `sweb.eval.x86_64.*` images used by the agent's interactive session. The `--cache_level instance` setting (default) caches all layers so repeated evaluations of the same instance are fast. Use `environment/tasks/swebench/scripts/pull_swebench_images.py --prepare-eval-images` (from `agent-evolve/`) to pre-build these images for fully offline evaluation.
