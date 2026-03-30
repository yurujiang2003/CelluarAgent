# Skill Genome: A Self-Evolving Agent Framework

> **Skill is All You Need** — a single-agent architecture where all intelligence is encoded as evolvable markdown skill files.

## Repository layout

```
.
├── README.md                 # This file
├── docs/                     # Architecture & design notes
│   ├── ARCHITECTURE_v2.md
│   └── ENVIRONMENT.md        # How to add a new task environment
└── agent-evolve/             # Runnable core (Python package + entrypoint)
    ├── main.py
    ├── requirements.txt
    ├── agent/                # Runtime (loop, tools, skill loader, soul.md)
    ├── environment/          # Tool runtime + pluggable task environments
    ├── evolve/               # Evolution engine + logs
    ├── example/              # Launch scripts (run_stepgame.sh, etc.)
    ├── monitor/              # Experiment recording & offline analysis
    └── skills/               # Cognitive + learned skill files
```

## Core Idea

This project implements a self-evolving agent that adapts to arbitrary environments without any model weight updates. All learning happens through **skill files** — structured markdown documents that the agent loads on demand and that evolve over time through a Reflect-Propose-Test cycle.

The system draws on two foundational concepts:

- **Biological evolution**: Skills are the agent's genome. New skills emerge (differentiation), existing skills improve (mutation), and useless skills are removed (apoptosis). Natural selection is driven by real task outcomes.
- **SWDV cognitive architecture**: Four cognitive dimensions — **Sense**, **World-model**, **Decide**, **Value** — organize the skill library and provide structured failure attribution that turns random trial-and-error into directed adaptation.

## Architecture (inside `agent-evolve/`)

```
main.py                  # Single entry point (REPL / single task / auto-evolve)
│
├── agent/               # Runtime (no evolution awareness)
│   ├── skills.py        # SkillLoader — two-layer skill injection
│   ├── loop.py          # AgentLoop — run / reflect / chat / reload
│   ├── llm_provider.py  # Multi-provider LLM abstraction (OpenAI/Anthropic/Gemini)
│   └── soul.md          # Layer 0 — always loaded, cognitive discipline
│
├── environment/         # Environment runtime and pluggable task adapters
│   ├── tool_library.py  # Common (task-agnostic) tool schemas
│   ├── tools.py         # EnvironmentRuntime — dispatch + permission policy
│   └── tasks/           # Pluggable task environments
│       ├── base.py      # TaskEnvironment abstract interface
│       ├── registry.py  # Central registry (one register() call per task)
│       ├── runtime.py   # RuntimeTaskHandler dataclass
│       └── stepgame/    # StepGame package (env, tools, data, runtime)
│
├── evolve/              # Evolution engine (no runtime awareness)
│   ├── engine.py        # EvolveEngine class (reflect / propose / test / cycle)
│   └── logs/            # Reflection logs + evolution changelog
│
├── monitor/             # Experiment recording & offline analysis
│
└── skills/
    ├── cognitive/       # Layer 1 — SWDV methodology (4 fixed files, on-demand)
    │   ├── sense/
    │   ├── world-model/
    │   ├── decide/
    │   └── value/
    └── learned/         # Layer 2 — domain skills (evolved, on-demand)
        └── ...
```

The `agent/`, `evolve/`, and `environment/` packages are fully decoupled. `main.py` is the only place that wires them together. Each task environment is a self-contained package under `environment/tasks/` — see [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for how to add a new one.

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

## Environment & Tooling

The runtime now supports two tool categories:

- **Workspace tools**: `bash`, `read_file`, `write_file`, `edit_file`
- **Task-environment tools**: `env_reset`, `env_observe`, `env_step`, `env_next`

### Generic task tool contract

The generic interface is designed for reuse across many benchmarks:

- `env_reset(task, split, seed?, shuffle?, limit?)` → initialize session and return first observation
- `env_observe()` → return current observation from active task
- `env_step(answer=...)` → apply action and return transition/reward payload
- `env_next()` → advance cursor and return next observation

### Current adapter: StepGame

`task="stepgame"` is implemented as a self-contained package at `environment/tasks/stepgame/`.

- Observation includes: `story`, `question`, `options`, `k_hop`, `split`, `sample_index`
- Action payload: `answer` (relation label)
- Reward: `1.0` if predicted label equals gold label, else `0.0`

## Quick Start

```bash
cd agent-evolve
pip install -r requirements.txt

# Set API keys (choose ONE provider; OpenAI is default)
# Option A: export in your shell (recommended for quick start)
export LLM_PROVIDER=openai
export OPENAI_API_KEY="..."
# export OPENAI_BASE_URL="..."   # optional: OpenAI-compatible endpoint/proxy

# Option B: put env vars in a local `.env` file (loaded automatically)
# (create agent-evolve/.env yourself; this repo may not ship .env.example)

# Interactive agent (no evolution)
python main.py

# Single task
python main.py --task "Explain how binary search works"

# Auto-run with evolution
python main.py --evolve --episodes 20 --evolve-every 5 --task "..."
```

Run all commands from **`agent-evolve/`** so imports and paths resolve correctly.

## Full run guide (REPL / single / evolve / StepGame)

### 1) Install

```bash
cd agent-evolve
pip install -r requirements.txt
```

### 2) Pick an LLM provider

This repo supports multiple providers via a unified interface (`agent/llm_provider.py`).
Select one with `LLM_PROVIDER` and set its API key.

- OpenAI (default):

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="..."
# Optional: OpenAI-compatible endpoint/proxy
# export OPENAI_BASE_URL="https://your-endpoint/v1"
```

- OpenAI-compatible providers (e.g. DeepSeek / other gateways):
  Keep `LLM_PROVIDER=openai`, set `OPENAI_BASE_URL` to the provider's OpenAI-compatible base URL
  (usually ends with `/v1`), and use that provider's key in `OPENAI_API_KEY`.

```bash
export LLM_PROVIDER=openai
export OPENAI_API_KEY="YOUR_PROVIDER_KEY"        # e.g. DeepSeek key
export OPENAI_BASE_URL="https://.../v1"          # provider's OpenAI-compatible base url
export MODEL_ID="provider-model-id"              # e.g. a DeepSeek model id
```

- Anthropic:

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY="..."
```

- Gemini (`google-genai`):

```bash
export LLM_PROVIDER=gemini
export GEMINI_API_KEY="..."   # or GOOGLE_API_KEY
```

Model selection is shared:

```bash
export MODEL_ID="gpt-4o"  # or an Anthropic/Gemini model id when using those providers
```

### 3) Run modes

- REPL (no evolution):

```bash
python main.py
```

- Single episode (no evolution):

```bash
python main.py --task "Solve the given problem."
```

- Auto-run with evolution:

```bash
python main.py --evolve --episodes 20 --evolve-every 5 --task "Solve the given problem."
```

### 4) Run StepGame end-to-end (no extra scripts)

StepGame is a tool-driven environment task (`env_reset/env_observe/env_step`) and is wired into auto-run.
Just set `--task stepgame` (or `stepgame:<split>`).

- Evolve on StepGame (validation split by default):

```bash
python main.py --evolve --episodes 20 --evolve-every 5 --task "stepgame"
```

- Choose split via suffix:

```bash
python main.py --evolve --episodes 20 --evolve-every 5 --task "stepgame:train"
python main.py --evolve --episodes 20 --evolve-every 5 --task "stepgame:test"
```

- Control StepGame sampling (optional):

```bash
export STEPGAME_SPLIT=validation   # default: validation (used when task is exactly "stepgame")
export STEPGAME_SEED=0             # default: 0
export STEPGAME_SHUFFLE=1          # default: 1 (set 0/false/no to disable)
```

Alternatively, use the convenience wrapper:

```bash
EPISODES=20 EVOLVE_EVERY=5 bash example/run_stepgame.sh
```

### 5) Outputs / logs

- Reflections: `agent-evolve/evolve/logs/reflections/episode_*.json`
- Evolution log: `agent-evolve/evolve/logs/evolution_log.md`
- Monitor runs (when using `--experiment` or wrapper): `agent-evolve/monitor/raw_logs/`

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | LLM backend: `openai` \| `anthropic` \| `gemini` |
| `MODEL_ID` | `gpt-4o` | Model id for the selected provider |
| `OPENAI_API_KEY` | — | OpenAI API key (when `LLM_PROVIDER=openai`) |
| `OPENAI_BASE_URL` | — | Optional OpenAI-compatible endpoint/proxy |
| `ANTHROPIC_API_KEY` | — | Anthropic API key (when `LLM_PROVIDER=anthropic`) |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | Gemini API key (when `LLM_PROVIDER=gemini`) |
| `EVOLVE_K` | `5` | Reflection window size for evolution |
| `STEPGAME_SPLIT` | `validation` | StepGame split when task is `stepgame` |
| `STEPGAME_SEED` | `0` | StepGame shuffle seed |
| `STEPGAME_SHUFFLE` | `1` | StepGame shuffle on/off |

## Documentation

- **[`docs/ARCHITECTURE_v2.md`](docs/ARCHITECTURE_v2.md)** — full architecture narrative (v2).
- **[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)** — how to add a new task environment.
- **[`agent-evolve/monitor/README.md`](agent-evolve/monitor/README.md)** — experiment monitoring & analysis.

## Extending to New Task Environments

Adding a new benchmark requires **three steps** — no changes to `agent/`, `evolve/`, or `main.py`:

1. Create a package `environment/tasks/<name>/` with `env.py`, `tool_library.py`, `runtime.py`, and `__init__.py` (exports a `register()` function).
2. Add **one line** in `environment/tasks/registry.py::_auto_register`.
3. Create `example/run_<name>.sh` (copy from `example/run_example.sh`).

See **[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md)** for a full step-by-step guide.

## Design Principles

1. **Skill is All You Need**: Every piece of learned knowledge is a markdown file. No hidden state, no databases, no weight updates.
2. **Single agent, many skills**: Capability grows by evolving the skill library, not by adding more agents.
3. **Directed evolution**: SWDV attribution tells the evolution engine *where* to improve, not just *that* it should improve.
4. **Environment universality**: The system adapts to any environment by evolving environment-specific skills. The cognitive core (soul + SWDV) is universal.
