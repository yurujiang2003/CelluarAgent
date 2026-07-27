# SeaBench / BrowserGym Integration

This directory contains the complete SeaBench runtime used by CelluarAgent's
CorpDesk experiments. The benchmark source, task data, web server, BrowserGym
adapter, AgentLab adapter, and OvOSkill policy adapter are vendored under
`CLWebBench/`; a separate SeaBench checkout is not required.

The vendored tree was synchronized from
`ArriettyCh/SeaBench` at upstream commit
`0db7459d5b24fb99a4a92cbca62f467d8dcc3916`, including the local AgentLab /
OvOSkill integration needed by these experiments.

## Quick Start

From the repository root:

```bash
bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh setup
export OPENROUTER_API_KEY="..."
MAX_PARALLEL=4 \
  bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh
```

The default command runs training followed by snapshot evaluation for both
`deepseek/deepseek-v3.2` and `z-ai/glm-5.1`. Each model runs:

- `no_sense`
- `no_world_model`
- `no_decide`
- `no_value`
- `no_swdv` (complete SWDV-layer ablation)

That is 10 isolated runs total. DeepSeek V3.2 is sent
`reasoning.enabled=false`; GLM-5.1 keeps its provider default.

The API key is read from `OPENROUTER_API_KEY`. If it is absent in an
interactive terminal, the script prompts without echoing it. The key is never
written to a command file or result directory.

## Common Runs

Train selected variants only:

```bash
PHASE=train MAX_PARALLEL=2 \
  bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh \
  no_sense no_value
```

Run a small smoke test:

```bash
PHASE=train EPISODES=5 EVOLVE_EVERY=5 \
  MODEL_KEY=openrouter/deepseek/deepseek-v3.2 \
  bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh no_swdv
```

Evaluate an existing run. Reuse the exact `RUN_ID` printed by training:

```bash
PHASE=eval RUN_ID=20260727-120000 \
  bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh no_sense
```

Resume interrupted training in place. Reuse the same `RUN_ID`; recorded
episodes and evolution cycles are skipped, while missing cycle boundaries are
recovered before later tasks continue:

```bash
PHASE=train RESUME=1 RUN_ID=20260727-120000 \
  bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh no_sense
```

Useful environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PHASE` | `train-eval` | `train`, `eval`, or both |
| `MODELS` | DeepSeek V3.2 and GLM-5.1 via OpenRouter | Comma-separated model matrix |
| `MODEL_KEY` | unset | Optional backward-compatible single-model override |
| `EPISODES` | `100` | Number of ordered CorpDesk training tasks |
| `EVOLVE_EVERY` | `5` | Evolution and snapshot interval |
| `TRAIN_START` | `1` | First 1-based CorpDesk training index |
| `EVAL_START` / `EVAL_END` | `101` / `132` | Snapshot evaluation range |
| `MAX_PARALLEL` | `1` | Concurrent variants and independent servers |
| `BASE_PORT` | `5001` | First server port; one port is used per variant |
| `RUN_ID` | timestamp | Stable identifier shared by train and eval |
| `RESUME` | `0` | Set to `1` to continue an interrupted training run in place |
| `PYTHON_BIN` | `python3` | Python executable or environment interpreter |

## Outputs

Each variant receives an isolated directory:

```text
agent-evolve/monitor/seabench-corpdesk-<variant>-<model>-<run-id>/
├── episodes/
├── evolve_cycles/
├── reflections/
├── skill_snapshots/       # JSON inventory: initial + every cycle
├── skill_files/           # complete skill tree: initial + every cycle
└── snapshot_tests/
    └── corpdesk-101-132/  # resumable per-snapshot AgentLab results
```

With 100 episodes and evolution every 5 episodes, a valid training run has 20
cycles and 21 entries in both snapshot directories. Snapshot evaluation writes
`.complete` or `.failed` markers and skips completed snapshots when resumed.

For reporting, the 32 held-out CorpDesk tasks are partitioned without rerunning:

- validation: `corpdesk_v1_101` through `corpdesk_v1_112` (12 tasks)
- test: `corpdesk_v1_113` through `corpdesk_v1_132` (20 tasks)

Select a snapshot using validation only, then report its test score. CorpDesk's
official reward is binary; `task_info.matched_points / total_points` can be
reported separately as partial credit.

Runtime logs are written under `agent-evolve/ablation_logs/seabench/<run-id>`.
Experiment outputs and secrets are excluded from Git.
