# Skill Genome: A Self-Evolving Agent Framework

> **Skill is All You Need** — a single-agent architecture where all intelligence is encoded as evolvable markdown skill files.

## Repository layout

```
.
├── README.md                 # This file
├── docs/                     # Architecture & design notes
│   └── ARCHITECTURE_v2.md
└── agent-evolve/             # Runnable core (Python package + entrypoint)
    ├── main.py
    ├── requirements.txt
    ├── agent/                # Runtime (loop, tools, skill loader, soul.md)
    ├── evolve/               # Evolution engine + logs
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
│   ├── tools.py         # Tool implementations (bash, read, write, edit)
│   ├── loop.py          # AgentLoop — run / reflect / chat / reload
│   └── soul.md          # Layer 0 — always loaded, cognitive discipline
│
├── evolve/              # Evolution engine (no runtime awareness)
│   ├── engine.py        # EvolveEngine class (reflect / propose / test / cycle)
│   └── logs/            # Reflection logs + evolution changelog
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

The `agent/` and `evolve/` packages are fully decoupled. `main.py` is the only place that wires them together.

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

## Quick Start

```bash
cd agent-evolve
pip install -r requirements.txt
cp .env.example .env   # set OPENAI_API_KEY (create .env if you have no example)

# Interactive agent (no evolution)
python main.py

# Single task
python main.py --task "Explain how binary search works"

# Auto-run with evolution
python main.py --evolve --episodes 20 --evolve-every 5 --task "..."
```

Run all commands from **`agent-evolve/`** so imports and paths resolve correctly.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | (required) | OpenAI API key |
| `OPENAI_BASE_URL` | — | Optional proxy / compatible endpoint |
| `MODEL_ID` | `gpt-4o` | Model to use |
| `EVOLVE_K` | `5` | Reflection window size for evolution |

## Documentation

- **`docs/ARCHITECTURE_v2.md`** — full architecture narrative (v2).

## Design Principles

1. **Skill is All You Need**: Every piece of learned knowledge is a markdown file. No hidden state, no databases, no weight updates.
2. **Single agent, many skills**: Capability grows by evolving the skill library, not by adding more agents.
3. **Directed evolution**: SWDV attribution tells the evolution engine *where* to improve, not just *that* it should improve.
4. **Environment universality**: The system adapts to any environment by evolving environment-specific skills. The cognitive core (soul + SWDV) is universal.
