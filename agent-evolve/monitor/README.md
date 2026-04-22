# Monitor — Experiment Tracking & Analysis

A three-layer monitoring system for `agent-evolve`. Layer 1 and Layer 2 are fully decoupled from the agent/evolve runtime (zero changes to `agent/` or `evolve/`). Layer 3 is a future real-time dashboard; its design is outlined below.

## Directory layout

```
monitor/
├── __init__.py
├── collector.py            # Layer 1 — ExperimentRecorder
├── loader.py               # Layer 2 — LogLoader
├── metrics.py              # Layer 2 — metric extraction helpers
├── notebooks/
│   ├── single_episode.ipynb       # per-episode inspector
│   └── experiment_dashboard.ipynb # full-experiment dashboard
├── raw_logs/               # (created at runtime) experiment data
│   └── <experiment_name>/
│       ├── meta.json
│       ├── episodes/
│       ├── evolve_cycles/
│       ├── skill_snapshots/   # JSON inventory only
│       └── skill_files/       # full copy of the skills dir (initial + after each evolve cycle)
└── README.md               # this file
```

---

## Layer 1: Data Collection

Layer 1 passively records experiment data to local JSON files. It is activated by passing `--experiment <name>` when running an evolve experiment.

### Quick start

```bash
python main.py --evolve \
    --experiment my_first_run \
    --task "Solve the given problem." \
    --episodes 10 \
    --evolve-every 5
```

Or use the convenience script:

```bash
EXPERIMENT=my_first_run TASK="Solve the problem." EPISODES=10 \
    bash example/run_experiment.sh
```

### What gets recorded

| File | Content | When |
|------|---------|------|
| `meta.json` | Model, config, git hash, timestamps | Run start/end |
| `episodes/episode_NNN.json` | Trace summary, reflection, timing, per-skill `load_skill` counts | After each episode |
| `evolve_cycles/cycle_NNN.json` | Proposal, result, timing | After each evolve cycle |
| `skill_snapshots/*.json` | Skill inventory at that point | Before episode 1 + after each evolve cycle |
| `skill_files/<seq>_*/` | Full tree copy of the skills directory (all `SKILL.md` and siblings) | Same times as snapshots |

**How many skill snapshots?** One **initial** copy before episode 1, then one full copy **after each evolve cycle** (after `engine.cycle()` and `agent.reload()`). Evolve runs when `episode % evolve_every == 0`. So the number of distinct skill trees on disk is:

`1 + ⌊episodes / evolve_every⌋`

Example: `--episodes 100 --evolve-every 10` → cycles at episodes 10, 20, …, 100 (10 cycles) → **11** trees: `0000_initial` plus `0010_after_cycle_010` … `0100_after_cycle_100`. Each lives in its own folder under `skill_files/` and `skill_snapshots/`, so they stay isolated for diffing or restore.

### Flags

| Flag | Default | Description |
|------|---------|-------------|
| `-e` / `--experiment` | None | Experiment name; enables monitoring when set |
| `--save-messages` | off | Also persist the full message history per episode (large) |

Each episode JSON includes **`load_skill_counts_by_name`** (every `load_skill` tool call, including failures) and **`skill_load_success_counts_by_name`** (successful loads only, from the trace list), plus **`total_load_skill_attempts`**, **`total_skill_load_successes`**, and **`num_unique_skills_loaded`**.

---

## Layer 2: Offline Analysis

Layer 2 reads the JSON files produced by Layer 1 and provides structured access + visualizations via Jupyter notebooks.

### Prerequisites

```bash
pip install pandas matplotlib jupyter
```

### Using the notebooks

```bash
cd monitor/notebooks
jupyter notebook
```

Open **`experiment_dashboard.ipynb`** and set `EXPERIMENT_DIR` to your run's path (e.g. `../raw_logs/my_first_run`). The notebook renders:

1. Score trajectory with rolling success rate
2. Tool usage over time (calls vs errors)
3. SWDV weakness heatmap (phase x episode)
4. Skill inventory size over time with diff annotations
5. Evolution cycle summary table
6. Episode duration chart
7. Full summary table

Open **`single_episode.ipynb`** to drill into one episode: SWDV attribution table, skill ratings, capability gap, and final response preview.

### Programmatic access

```python
from monitor.loader import LogLoader
from monitor.metrics import episode_summary, evolve_acceptance, swdv_weakness_matrix

loader = LogLoader("monitor/raw_logs/my_first_run")
df = loader.to_dataframe()           # pandas DataFrame, one row per episode
cycles = loader.evolve_cycles()      # list of cycle dicts
acceptance = evolve_acceptance(cycles)
```

### Available metrics

**Per-episode** (`metrics.episode_summary`):
- `duration_sec`, `num_tool_calls`, `tool_error_count`, `tool_error_rate`
- `skills_loaded`, `skills_loaded_count`
- `outcome_success`, `outcome_score`, `outcome_source`
- `swdv_statuses`, `swdv_weakest`
- `gap_phase`, `gap_type`, `gap_description`
- `evidence_coverage`, `attribution_stability`

**Cross-experiment**:
- `success_rate_rolling(df, window)` — rolling success rate Series
- `score_trajectory(df)` — mean, std, raw values
- `evolve_acceptance(cycles)` — kept/reverted/probation counts
- `skill_timeline(snapshots)` — skill count over time
- `skill_diff(before, after)` — added/removed/kept skills
- `swdv_weakness_matrix(episodes)` — numeric matrix for heatmaps
- `tool_usage_over_time(episodes)` — per-episode tool counts

---

## Layer 3: Real-time Monitoring (Design — not yet implemented)

### Goal

Show live agent behavior during an episode: LLM messages, tool calls, reflection steps, and evolve decisions in a browser-based timeline UI.

### Architecture

```
AgentLoop / EvolveEngine
      │
      │  emit(event_type, data)
      ▼
MonitorEmitter (Protocol)
      │
      ▼
SSE HTTP server  ──── text/event-stream ────►  React/Next.js frontend
(localhost:PORT)                                (standalone project)
```

### Abstract interface

```python
from typing import Protocol

class MonitorEmitter(Protocol):
    def emit(self, event_type: str, data: dict) -> None: ...
```

`AgentLoop` and `EvolveEngine` would each accept an optional `emitter` parameter. When `None`, there is zero overhead.

### Event catalogue

| Event | Source | Key data |
|-------|--------|----------|
| `episode_start` | AgentLoop.run | task |
| `episode_end` | AgentLoop.run | final_response, duration |
| `llm_request` | AgentLoop._loop | messages count |
| `llm_response` | AgentLoop._loop | content preview, token usage |
| `tool_call` | AgentLoop._loop | tool name, args |
| `tool_result` | AgentLoop._loop | result preview |
| `reflect_start` | AgentLoop.reflect | — |
| `reflect_step` | AgentLoop.reflect | step name, raw output |
| `reflect_end` | AgentLoop.reflect | normalized reflection |
| `evolve_propose` | EvolveEngine.propose | proposal |
| `evolve_apply` | EvolveEngine.apply | skill name, action |
| `evolve_test` | EvolveEngine.test | scores |
| `evolve_result` | EvolveEngine.cycle | result |

### Communication: SSE (Server-Sent Events)

Data flows one direction (backend -> frontend), making SSE a better fit than WebSocket:
- Auto-reconnect built into the browser `EventSource` API
- No additional library needed on the Python side (plain `text/event-stream` HTTP response)
- Implementation: a lightweight async server (e.g. `starlette` or `aiohttp`) in `monitor/server.py` that reads from an in-process `asyncio.Queue` and streams events

### Frontend

- **Stack**: Next.js (React), purely static, no server-side logic
- **Location**: A separate top-level directory (e.g. `monitor-ui/`) or a separate repository — fully decoupled from `agent-evolve`
- **Connection**: `new EventSource("http://localhost:<PORT>/events")`
- **UI**: Chat-message-style timeline with collapsible tool call details, reflection sections, and evolve decisions
- **State**: Frontend maintains an in-memory event buffer; no persistence needed (Layer 1 handles that)
