# OOD Evaluation — IFEval / AlpacaEval 1.0 / AlpacaEval 2.0

Two-stage out-of-distribution evaluation scripts for testing
IFBench-evolved skills (or any other skill checkpoint) on tasks
the agent has never been trained against.

## What's here

| Script                         | Benchmark           | Reference (judge target)         | Verifier         |
| ------------------------------ | ------------------- | -------------------------------- | ---------------- |
| `run_ifeval_eval.sh`           | IFEval              | n/a (deterministic)              | `ifeval_lib`     |
| `run_alpaca_eval_eval.sh`      | AlpacaEval 1.0      | `text-davinci-003`               | LLM judge        |
| `run_alpaca_eval2_eval.sh`     | AlpacaEval 2.0      | `gpt-4-1106-preview` (much harder) | LLM judge        |

All three scripts run the same two stages by default:

1. **Static model** — `python main.py --eval` with NO `--skills-dir`,
   so the agent uses only its base model.
2. **Skill checkpoint** — same eval but with `--skills-dir CHECKPOINT_DIR`
   so the agent loads the trained skill files.

Both stages run in parallel (`--parallel-episodes 100` by default) and
write per-stage `eval_summary.json` files plus a combined
`ood_eval_summary.{json,csv}` under
`monitor/raw_logs/<RUN_GROUP>/`.

## Quickstart

```bash
# 1. Prepare datasets (one-time, ~30s):
python environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py
python environment/tasks/alpaca_eval/scripts/prepare_alpaca_eval_dataset.py

# 2. Run all three OOD evals against an IFBench checkpoint:
export CHECKPOINT_DIR=monitor/raw_logs/ifbench_glm_all/skill_files/0100_after_cycle_100

bash example/ood/run_ifeval_eval.sh
bash example/ood/run_alpaca_eval_eval.sh
bash example/ood/run_alpaca_eval2_eval.sh

# 3. Inspect results:
ls monitor/raw_logs/*ood*
```

## Common toggles

| Env var               | Default | Effect                                         |
| --------------------- | ------- | ---------------------------------------------- |
| `RUN_STATIC=0`        | `1`     | Skip stage 1 (static model)                    |
| `RUN_CHECKPOINT=0`    | `1`     | Skip stage 2 (skill checkpoint)                |
| `OOD_PARALLEL=N`      | `100`   | Concurrent eval workers                        |
| `OOD_MAX_TURNS=N`     | `20`    | Max tool turns per episode                     |
| `EVAL_DATASET_FILE=…` | `*_test.jsonl` | Override eval split (e.g. `*_full.jsonl`) |
| `RESUME=0`            | `1`     | Force re-run instead of skipping done summaries|
| `DRY_RUN=1`           | unset   | Print commands without launching               |

## Datasets

All three benchmarks use **100-prompt test pools** sampled with
`seed=12345` from the upstream:

- IFEval: 100 / 541 prompts from `google/IFEval` (HF `train` split).
- AlpacaEval 1.0: 100 / 805 prompts from `tatsu-lab/alpaca_eval`
  (`alpaca_eval.json`).
- AlpacaEval 2.0: SAME 100 prompts as 1.0 (paired ids), but with
  `gpt-4-1106-preview` references (`alpaca_eval_gpt4_baseline.json`).

The seeded shuffle uses `test-first slicing`: the leading 100 indices
of the seeded permutation become the test pool, so the test set is
stable across runs and across variant pairings (1.0 ↔ 2.0).

## LLM judge (AlpacaEval only)

The two AlpacaEval scripts call an LLM judge for every prompt. The
judge is independent of the agent's own LLM — using the agent's model
to judge itself would inject self-preference bias and defeat the
point of an OOD evaluation.

### Default judge

`gpt-4o-mini` (one of AlpacaEval 2.0's official annotators, ~97%
agreement with `gpt-4-turbo`, ~$0.05 per 100-prompt run).

The judge model is auto-selected based on `OPENAI_BASE_URL`:

- `OPENAI_BASE_URL` points at OpenRouter → `openai/gpt-4o-mini`
- otherwise → `gpt-4o-mini-2024-07-18` (direct OpenAI)

### Override env vars

```bash
# Use a different model:
export ALPACAEVAL_JUDGE_MODEL=qwen/qwen3-235b-a22b   # accessible from PRC

# Use a separate API key / endpoint just for the judge
# (e.g. agent runs on OpenRouter, judge runs on direct OpenAI):
export ALPACAEVAL_JUDGE_API_KEY=sk-…
unset ALPACAEVAL_JUDGE_BASE_URL          # → default https://api.openai.com/v1
export ALPACAEVAL_JUDGE_MODEL=gpt-4o-mini-2024-07-18
```

### Cost / time per 100-prompt run

| Item                | Estimate                                     |
| ------------------- | -------------------------------------------- |
| Agent LLM calls     | depends on `MAX_TURNS` and agent model       |
| Judge API spend     | ~$0.05 (gpt-4o-mini), ~$0.50 (gpt-4-turbo)   |
| Judge wall time     | ~2–8 min, runs inline inside `env_step`      |

## Output structure

```
monitor/raw_logs/
├── <RUN_GROUP>/
│   ├── ood_eval_summary.json   # combined summary of both stages
│   └── ood_eval_summary.csv    # same in CSV form
├── <RUN_GROUP>__static/
│   ├── eval_summary.json       # written by main.py for stage 1
│   └── episodes/               # per-episode trace JSONs
└── <RUN_GROUP>__ckpt_<name>/
    ├── eval_summary.json       # stage 2
    └── episodes/
```
