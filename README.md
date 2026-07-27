# OvOSkills: Cognitive-Driven Skill Evolution of Language Agents

A framework that enables an LLM agent to evolve purely by rewriting its own skill files, guided by structured cognitive failure attribution. No model weight updates, no hand-written heuristics — the agent adapts to arbitrary environments by evolving a library of markdown skill files through SWDV-structured self-reflection.

## Repository Layout

```
.
├── README.md
└── agent-evolve/              # Core Python package + entrypoint
    ├── main.py                # Single entry point (REPL / single task / auto-evolve)
    ├── requirements.txt
    ├── agent/                 # Agent runtime (loop, tools, skills, LLM abstraction)
    ├── environment/           # Tool runtime + pluggable task environments
    ├── evolve/                # Evolution engine (reflect → propose → apply)
    ├── example/               # Launch scripts per benchmark
    ├── monitor/               # Experiment recording & offline analysis
    ├── skills/                # Cognitive + learned skill files
    └── tests/
```

## Core Idea

Existing approaches to self-improving language agents face two limitations: (i) skill libraries rely on manual engineering and human feedback; and (ii) self-improving agents learn from weakly structured reflections that miss *where* and *how* to correct failures.

OvOSkills addresses both by introducing a **fixed cognitive scaffold** — a global prior ("soul") that governs overall behavior, together with four frozen cognitive skills: **Sense**, **World-model**, **Decide**, and **Value** (SWDV) — which decompose every task into cognitive stages and steer reflection toward stage-level failure attribution. After each attempt, the agent produces an SWDV-structured reflection tying outcomes to specific stages; a skill-evolution engine then uses these reflections to create, revise, delete, or retain learned skills.

The key design principles:

- **Skill is All You Need**: Every piece of learned knowledge is a markdown `SKILL.md` file. No hidden state, no databases, no weight updates. The agent's learned state is explicit, auditable, and portable.
- **Single agent, many skills**: Capability grows by evolving the skill library, not by adding more agents.
- **Directed evolution via SWDV**: Structured failure attribution tells the evolution engine *where* to improve (which cognitive stage failed), not just *that* it should improve.
- **Environment universality**: The system adapts to any environment by evolving environment-specific learned skills. The language model, global prior, and cognitive scaffold remain fixed.

## Architecture

```
main.py                       # Single entry point
│
├── agent/                    # Frozen runtime (no evolution awareness)
│   ├── loop.py               # AgentLoop — run / reflect / chat / reload
│   ├── skills.py             # SkillLoader — two-layer skill injection
│   ├── llm_provider.py       # Multi-provider LLM (OpenAI / Anthropic / Gemini)
│   ├── cognitive_config.py   # SWDV cognitive mode configuration
│   ├── value.py              # Value-based post-episode reflection
│   └── soul.md               # S0: Global prior — always loaded
│
├── environment/              # Environment runtime + pluggable task adapters
│   ├── tools.py              # EnvironmentRuntime — dispatch + permission policy
│   ├── tool_library.py       # Common (task-agnostic) tool schemas
│   ├── benchmark_adapters.py # Benchmark adapter layer (pool/episode/cache)
│   └── tasks/                # Pluggable task environments
│       ├── base.py           # TaskEnvironment abstract interface
│       ├── registry.py       # Central registry (one register() call per task)
│       ├── runtime.py        # RuntimeTaskHandler dataclass
│       ├── swebench/         # SWE-Bench Lite (repository-level bug fixing)
│       ├── terminal_bench/   # Terminal-Bench (multi-step terminal tasks)
│       ├── terminal_bench_2/ # Terminal-Bench v2
│       ├── ifbench/          # IFBench (instruction following)
│       ├── alpaca_eval/      # AlpacaEval 1.0 & 2.0 (OOD generalization)
│       └── SEABench/         # SEABench (stateful web-environment actions)
│
├── evolve/                   # Evolution engine (no runtime awareness)
│   ├── engine.py             # EvolveEngine — analyze reflections → propose skill edit
│   └── logs/                 # Reflection logs + evolution changelog
│
├── monitor/                  # Experiment recording & offline analysis
│
└── skills/
    ├── cognitive/            # Sc: Fixed SWDV cognitive skills
    │   ├── sense/
    │   ├── world-model/
    │   ├── decide/
    │   └── value/
    └── learned/              # Sl: Evolvable learned skills (SKILL.md files)
```

The `agent/`, `evolve/`, and `environment/` packages are fully decoupled. `main.py` is the only place that wires them together.

## Layered Skill Library

The skill library separates stable agent-level guidance from experience-dependent knowledge:


| Layer                | Symbol | Files                         | Mutability | Role                                                                                   |
| -------------------- | ------ | ----------------------------- | ---------- | -------------------------------------------------------------------------------------- |
| **Global Prior**     | S0     | `agent/soul.md`               | Fixed      | Defines the agent's role, operating principles, and skill-usage discipline             |
| **Cognitive Skills** | Sc     | `skills/cognitive/*/SKILL.md` | Fixed      | SWDV scaffold — four reusable cognitive procedures (Sense, World-model, Decide, Value) |
| **Learned Skills**   | Sl     | `skills/learned/*/SKILL.md`   | Evolves    | Task-facing knowledge accumulated through experience                                   |


At runtime, only YAML descriptions of Sc and Sl are injected into the system prompt. The agent loads full skill bodies on demand via `load_skill("name")`, keeping the prompt compact while letting the library scale.

## Evolution Cycle

In each episode, the agent acts with its current skills, records a trajectory and outcome, then produces an **SWDV-structured reflection** — a record that summarizes what happened, which skills were useful or misleading, identifies the SWDV phase responsible for the main success or failure, and proposes what kind of capability change is needed.

Every K episodes, the evolution engine reads recent reflections and the current learned skill library, then proposes a single targeted edit:

```
Episode → Trajectory + Outcome → SWDV Reflection → (accumulate K)
    → Evolution Engine → {CREATE | MODIFY | DELETE | NONE} → Updated Sl
```

- **CREATE**: Add a new skill when reflections repeatedly reveal a missing capability.
- **MODIFY**: Update an existing skill when it is useful but incomplete, unclear, or repeatedly misused.
- **DELETE**: Remove a skill when evidence shows it is unused, misleading, or harmful.
- **NONE**: Leave the library unchanged when evidence is not strong enough.

Only the learned skills evolve; the language model, global prior, and cognitive skills remain fixed throughout.

## Supported Benchmarks


| Benchmark                | Task Type             | Description                                                                |
| ------------------------ | --------------------- | -------------------------------------------------------------------------- |
| **SWE-Bench Lite**       | Software Engineering  | Resolve real GitHub issues with code patches, verified by regression tests |
| **Terminal-Bench**       | Terminal Operations   | Multi-step command-line problem solving in sandboxed environments          |
| **IFBench**              | Instruction Following | Precise instruction following under unseen, verifiable output constraints  |
| **SEABench**             | Stateful Web Actions  | Structured state/action submission for web-style workflows                 |
| **AlpacaEval 1.0 & 2.0** | Open-ended Generation | OOD generalization target for cross-benchmark skill transfer               |


## Quick Start

```bash
cd agent-evolve
pip install -r requirements.txt

# Set API keys (choose ONE provider; OpenAI is default)
export LLM_PROVIDER=openai
export OPENAI_API_KEY="..."
# export OPENAI_BASE_URL="..."   # optional: OpenAI-compatible endpoint/proxy
export MODEL_ID="gpt-4o"         # or any model your provider supports
```

### Run Modes

```bash
# Interactive agent (no evolution)
python main.py

# Single episode (no evolution)
python main.py --task "Explain how binary search works"

# Auto-run with evolution (100 episodes, evolve every 5)
python main.py --evolve --episodes 100 --evolve-every 5 --task "..."
```

## Benchmark Setup & Run Guide

All commands below assume you are in `agent-evolve/`.

---

### SWE-Bench Lite

**Prerequisites**: Docker daemon running (x86_64 images; Apple Silicon needs Rosetta via Docker Desktop), Python `swebench` package (included in `requirements.txt`).

```bash
# 1. Download dataset from HuggingFace → local JSONL + manifest
python environment/tasks/swebench/scripts/prepare_swebench_dataset.py

# 2. Pull per-instance Docker eval images (takes a while; ~2 GB each)
python environment/tasks/swebench/scripts/pull_swebench_images.py \
    --dataset-path environment/tasks/swebench/data/

# 3. (Optional) Prepare offline harness evaluation images
python environment/tasks/swebench/scripts/pull_swebench_images.py \
    --dataset-path environment/tasks/swebench/data/ --prepare-eval-images
```

**Run**:

```bash
# Train with evolution
bash example/swebench/run_swebench_train.sh
# Parallel training
bash example/swebench/run_swebench_train_parallel.sh
# Evaluation
bash example/swebench/run_swebench_eval.sh
```

Key env vars: `SWEBENCH_LOCAL_DATASET`, `SWEBENCH_OFFLINE=1` (auto-set when local data exists), `SWEBENCH_SUBSET`, `SWEBENCH_SPLIT`, `SWEBENCH_TIMEOUT`, `SWEBENCH_EVALUATE`.

---

### Terminal-Bench

**Prerequisites**: Docker + docker compose.

```bash
# 1. Clone upstream repo + build local dataset + task artifacts
python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py
```

This clones the upstream terminal-bench repository, copies task Dockerfiles/compose files to `environment/tasks/terminal_bench/artifacts/tasks/`, and writes `data/train_instances.jsonl` + `manifest.json`. Each episode builds Docker images on-the-fly via `docker compose`.

**Run**:

```bash
bash example/run_terminal_bench.sh
```

Key env vars: `TB_SPLIT` (train/test), `TB_TASK_ID` (optional, pin single task), `TB_TIMEOUT`, `TB_BUILD_TIMEOUT`.

---

### Terminal-Bench v2

**Prerequisites**: Docker (images pulled from Docker Hub automatically).

```bash
# 1. Clone upstream repo + build local dataset
python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py
```

Prebuilt images are pulled from Docker Hub at episode reset time (no local build step).

**Run**:

```bash
bash example/run_terminal_bench_2.sh
# Checkpoint-based evaluation
bash example/run_terminal_bench_2_eval_checkpoints.sh
```

Key env vars: `TB2_SPLIT` (train/test/full), `TB2_TASK_ID`, `TB2_TIMEOUT`, `TB2_BUILD_TIMEOUT`.

---

### IFBench

**Prerequisites**: None beyond `pip install -r requirements.txt`. Verifier library is vendored in `ifbench/ifbench_lib/`. Upstream data is bundled as `ifbench_upstream.jsonl` for fully offline preparation.

```bash
# 1. Prepare train/val/test splits (works fully offline from vendored upstream data)
python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py
```

**Run**:

```bash
# Smoke test (stages 0-2: offline probe, tiny train, parallel eval)
bash example/ifbench/smoke_test_ifbench.sh
# Parallel training
bash example/ifbench/run_ifbench_train_parallel.sh
# Checkpoint evaluation
bash example/ifbench/run_ifbench_eval_checkpoints.sh
```

Key env vars: `IFBENCH_LOCAL_DATASET`, `IFBENCH_SPLIT`, `IFBENCH_OFFLINE=1`.

---

### AlpacaEval (v1 & v2)

**Prerequisites**: HTTPS access to HuggingFace for initial dataset download. Upstream data is cached locally after first download. A **judge LLM** API endpoint is needed for scoring (defaults to the same provider as `OPENAI_API_KEY`).

```bash
# 1. Download upstream datasets + produce train/val/test splits
python environment/tasks/alpaca_eval/scripts/prepare_alpaca_eval_dataset.py
```

**Run** (used as OOD evaluation target for cross-benchmark skill transfer):

```bash
bash example/ood/run_alpaca_eval_eval.sh    # AlpacaEval 1.0
bash example/ood/run_alpaca_eval2_eval.sh   # AlpacaEval 2.0
```

Key env vars: `ALPACAEVAL_VARIANT` (alpaca_eval / alpaca_eval_2), `ALPACAEVAL_SPLIT`, `ALPACAEVAL_LOCAL_DATASET`, `ALPACAEVAL_JUDGE_MODEL`, `ALPACAEVAL_JUDGE_API_KEY`, `ALPACAEVAL_JUDGE_BASE_URL`.

---

### SEABench

**Prerequisites**: Task data (definitions, catalogs, ontologies) is bundled under `environment/tasks/SEABench/CLWebBench/`. No Docker is required — evaluation is rule-based and runs entirely in-process.

```bash
# No separate data preparation step needed — data ships with the repository.
# Optional: regenerate worlds from authoring sources (only after editing task definitions):
#   cd environment/tasks/SEABench/CLWebBench
#   python scripts/generate_shopping_world.py
#   python scripts/generate_corpdesk_v2.py
```

**Run**:

```bash
bash example/run_seabench.sh
# Specify sub-environment:
SEABENCH_ENV=corpdesk bash example/run_seabench.sh
# Pin a single task:
SEABENCH_TASK_ID=shop_iccl1_001 EPISODES=1 bash example/run_seabench.sh
```

Key env vars: `SEABENCH_ROOT`, `SEABENCH_ENV` (shopping/corpdesk), `SEABENCH_TASK_ID`, `SEABENCH_SEED`, `SEABENCH_SHUFFLE`, `SEABENCH_REWARD_MODE` (binary/fractional).

**BrowserGym + AgentLab SWDV ablations** use the same vendored benchmark and
run the real CorpDesk web UI. From the repository root:

```bash
# One-time AgentLab, BrowserGym, and Playwright setup
bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh setup

# Four leave-one-out ablations + complete no-SWDV, for DeepSeek and GLM
export OPENROUTER_API_KEY="..."
MAX_PARALLEL=4 \
  bash agent-evolve/example/seabench/run_corpdesk_swdv_ablation.sh
```

The launcher runs both `deepseek/deepseek-v3.2` (without thinking) and
`z-ai/glm-5.1`. For each model it trains the four leave-one-out SWDV
ablations plus complete no-SWDV on CorpDesk 1-100, evolves and snapshots every
five episodes, evaluates every snapshot on 101-132, and writes validation/test
summaries using 101-112 as validation and 113-132 as test. See
`agent-evolve/environment/tasks/SEABench/README.md` for variants, resume
commands, output layout, and all configuration variables.

---

## LLM Provider Configuration

This repo supports multiple providers via a unified interface (`agent/llm_provider.py`).


| Provider                              | Variables                                                                 |
| ------------------------------------- | ------------------------------------------------------------------------- |
| **OpenAI** (default)                  | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`       |
| **OpenAI-compatible** (e.g. DeepSeek) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL=https://.../v1` |
| **Anthropic**                         | `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`                             |
| **Gemini**                            | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`               |


## Key Environment Variables


| Variable          | Default  | Description                                    |
| ----------------- | -------- | ---------------------------------------------- |
| `LLM_PROVIDER`    | `openai` | LLM backend: `openai` | `anthropic` | `gemini` |
| `MODEL_ID`        | `gpt-4o` | Model id for the selected provider             |
| `OPENAI_API_KEY`  | —        | API key (when `LLM_PROVIDER=openai`)           |
| `OPENAI_BASE_URL` | —        | Optional OpenAI-compatible endpoint/proxy      |
| `EVOLVE_K`        | `5`      | Reflection window size for evolution           |


## Extending to New Task Environments

Adding a new benchmark requires **three steps** — no changes to `agent/`, `evolve/`, or `main.py`:

1. Create a package `environment/tasks/<name>/` with `env.py`, `tool_library.py`, `runtime.py`, and `__init__.py` (exports a `register()` function).
2. Add **one line** in `environment/tasks/registry.py::_auto_register`.
3. Create `example/run_<name>.sh` (copy from `example/run_example.sh`).

## Outputs & Logs

- Reflections: `evolve/logs/reflections/episode_*.json`
- Evolution log: `evolve/logs/evolution_log.md`
- Monitor runs: `monitor/raw_logs/`
