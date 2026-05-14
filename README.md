# Skill Genome: A Self-Evolving Agent Framework

> **Skill is All You Need** — a single-agent architecture where all intelligence is encoded as evolvable markdown skill files. No model weight updates, no hand-written heuristics — the agent adapts to arbitrary environments by evolving its skill library through structured self-reflection.

## Repository Layout

```
.
├── README.md
├── docs/
└── agent-evolve/              # Core Python package + entrypoint
    ├── main.py                # Single entry point (REPL / single task / auto-evolve)
    ├── requirements.txt
    ├── agent/                 # Agent runtime (loop, tools, skills, LLM abstraction)
    ├── environment/           # Tool runtime + pluggable task environments
    ├── evolve/                # Evolution engine (reflect → propose → test → keep/revert)
    ├── example/               # Launch scripts per benchmark
    ├── monitor/               # Experiment recording & offline analysis
    ├── skills/                # Cognitive + learned skill files
    └── tests/
```

## Core Idea

This project implements a self-evolving agent that adapts to arbitrary environments **without any model weight updates**. All learning happens through **skill files** — structured markdown documents that the agent loads on demand and that evolve through a Reflect-Propose-Test cycle.

The system draws on two foundational concepts:

- **Biological evolution**: Skills are the agent's genome. New skills emerge (differentiation), existing skills improve (mutation), and useless skills are removed (apoptosis). Natural selection is driven by real task outcomes.
- **SWDV cognitive architecture**: Four cognitive dimensions — **Sense**, **World-model**, **Decide**, **Value** — organize the skill library and provide structured failure attribution that turns random trial-and-error into directed adaptation.

## Architecture

```
main.py                       # Single entry point
│
├── agent/                    # Runtime (no evolution awareness)
│   ├── loop.py               # AgentLoop — run / reflect / chat / reload
│   ├── skills.py             # SkillLoader — two-layer skill injection
│   ├── llm_provider.py       # Multi-provider LLM (OpenAI / Anthropic / Gemini)
│   ├── cognitive_config.py   # SWDV cognitive mode configuration
│   ├── value.py              # Value-based scoring and evaluation
│   └── soul.md               # Layer 0 — always loaded, cognitive discipline
│
├── environment/              # Environment runtime + pluggable task adapters
│   ├── tools.py              # EnvironmentRuntime — dispatch + permission policy
│   ├── tool_library.py       # Common (task-agnostic) tool schemas
│   ├── benchmark_adapters.py # Benchmark adapter layer (pool/episode/cache)
│   └── tasks/                # Pluggable task environments
│       ├── base.py           # TaskEnvironment abstract interface
│       ├── registry.py       # Central registry (one register() call per task)
│       ├── runtime.py        # RuntimeTaskHandler dataclass
│       ├── swebench/         # SWE-Bench (software engineering)
│       ├── terminal_bench/   # Terminal-Bench (terminal operations)
│       ├── terminal_bench_2/ # Terminal-Bench v2
│       ├── ifbench/          # IFBench (instruction following)
│       ├── alpaca_eval/      # AlpacaEval 1.0 & 2.0 (open-ended generation)
│       └── SEABench/         # SEABench (stateful web-environment actions)
│
├── evolve/                   # Evolution engine (no runtime awareness)
│   ├── engine.py             # EvolveEngine (reflect / propose / test / cycle)
│   └── logs/                 # Reflection logs + evolution changelog
│
├── monitor/                  # Experiment recording & offline analysis
│
└── skills/
    ├── cognitive/            # Layer 1 — SWDV methodology (4 fixed files)
    │   ├── sense/
    │   ├── world-model/
    │   ├── decide/
    │   └── value/
    └── learned/              # Layer 2 — domain skills (evolved, on-demand)
```

The `agent/`, `evolve/`, and `environment/` packages are fully decoupled. `main.py` is the only place that wires them together.

## The Three-Layer Skill Genome

| Layer | Files | Loading | Mutability | Content |
|-------|-------|---------|------------|---------|
| **Soul** | `agent/soul.md` | Always in system prompt | Slowest | WHY — identity, cognitive discipline, skill-use rules |
| **Cognitive** | `skills/cognitive/*/SKILL.md` | On demand | Slow (modify only) | HOW — general methodology for each SWDV phase |
| **Learned** | `skills/learned/*/SKILL.md` | On demand | Fast (create/modify/delete) | WHAT — domain-specific knowledge and strategies |

Skills are loaded via a two-layer injection mechanism:
- **Layer 1**: Skill names and descriptions are always visible in the system prompt (~100 tokens each).
- **Layer 2**: Full skill body is injected only when the agent calls `load_skill("name")`.

## Evolution Cycle

After each episode the agent produces a structured **reflection** (SWDV-attributed self-assessment). Every K episodes, the evolution engine analyzes accumulated reflections and proposes exactly one skill change:

```
Episode → Reflect → (accumulate K) → Propose → Apply → Test → Keep / Revert
```

- **Reflect**: Structured YAML with per-phase attribution, skill usage assessment, and capability gap identification.
- **Propose**: One of create / modify / delete on a learned skill, targeted at the weakest SWDV dimension.
- **Test**: Validated against a held-out set (if available) or enters a probation period.

## Supported Benchmarks

| Benchmark | Task Type | Env Tools | Description |
|-----------|-----------|-----------|-------------|
| **SWE-Bench** | Software Engineering | `env_reset` / `env_step` (Docker) | Resolve GitHub issues with code patches |
| **Terminal-Bench** | Terminal Operations | `env_reset` / `env_step` (Docker) | Complete terminal-based tasks |
| **Terminal-Bench v2** | Terminal Operations | `env_reset` / `env_step` (Docker) | Extended terminal benchmark |
| **IFBench** | Instruction Following | `env_reset` / `env_step` | Follow complex multi-constraint instructions |
| **AlpacaEval** | Open-ended Generation | `env_reset` / `env_step` | Generate high-quality responses (v1 & v2) |
| **SEABench** | Stateful Web Actions | `env_reset` / `env_step` | Submit JSON state/actions for web environments |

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

# Auto-run with evolution
python main.py --evolve --episodes 20 --evolve-every 5 --task "..."
```

## Benchmark Setup & Run Guide

All commands below assume you are in `agent-evolve/`.

---

### SWE-Bench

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

**Run** (typically used as OOD evaluation target):

```bash
bash example/ood/run_alpaca_eval_eval.sh    # AlpacaEval 1.0
bash example/ood/run_alpaca_eval2_eval.sh   # AlpacaEval 2.0
```

Key env vars: `ALPACAEVAL_VARIANT` (alpaca_eval / alpaca_eval_2), `ALPACAEVAL_SPLIT`, `ALPACAEVAL_LOCAL_DATASET`, `ALPACAEVAL_JUDGE_MODEL`, `ALPACAEVAL_JUDGE_API_KEY`, `ALPACAEVAL_JUDGE_BASE_URL`.

---

### SEABench

**Prerequisites**: The CLWebBench data (task definitions, catalogs, ontologies) is bundled under `environment/tasks/SEABench/CLWebBench/`. No Docker is required — evaluation is rule-based and runs entirely in-process.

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

---

## LLM Provider Configuration

This repo supports multiple providers via a unified interface (`agent/llm_provider.py`).

| Provider | Variables |
|----------|-----------|
| **OpenAI** (default) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` |
| **OpenAI-compatible** (e.g. DeepSeek) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL=https://.../v1` |
| **Anthropic** | `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY` |
| **Gemini** | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY` or `GOOGLE_API_KEY` |

## Key Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | LLM backend: `openai` \| `anthropic` \| `gemini` |
| `MODEL_ID` | `gpt-4o` | Model id for the selected provider |
| `OPENAI_API_KEY` | — | API key (when `LLM_PROVIDER=openai`) |
| `OPENAI_BASE_URL` | — | Optional OpenAI-compatible endpoint/proxy |
| `EVOLVE_K` | `5` | Reflection window size for evolution |

## Extending to New Task Environments

Adding a new benchmark requires **three steps** — no changes to `agent/`, `evolve/`, or `main.py`:

1. Create a package `environment/tasks/<name>/` with `env.py`, `tool_library.py`, `runtime.py`, and `__init__.py` (exports a `register()` function).
2. Add **one line** in `environment/tasks/registry.py::_auto_register`.
3. Create `example/run_<name>.sh` (copy from `example/run_example.sh`).

## Outputs & Logs

- Reflections: `evolve/logs/reflections/episode_*.json`
- Evolution log: `evolve/logs/evolution_log.md`
- Monitor runs: `monitor/raw_logs/`

## Design Principles

1. **Skill is All You Need**: Every piece of learned knowledge is a markdown file. No hidden state, no databases, no weight updates.
2. **Single agent, many skills**: Capability grows by evolving the skill library, not by adding more agents.
3. **Directed evolution**: SWDV attribution tells the evolution engine *where* to improve, not just *that* it should improve.
4. **Environment universality**: The system adapts to any environment by evolving environment-specific skills. The cognitive core (soul + SWDV) is universal.
