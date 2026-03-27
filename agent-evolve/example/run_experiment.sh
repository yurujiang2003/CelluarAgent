#!/usr/bin/env bash
# run_experiment.sh — convenience wrapper for a monitored evolve run.
#
# Usage:
#   bash example/run_experiment.sh                   # use defaults
#   TASK="your task" EPISODES=20 bash example/run_experiment.sh
#   TASK="stepgame" EPISODES=20 bash example/run_experiment.sh
#   TASK="stepgame:test" EPISODES=20 STEPGAME_SEED=0 bash example/run_experiment.sh
#
# Edit the variables below to configure your experiment.
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters (override via environment) ─────────────────────────
EXPERIMENT="${EXPERIMENT:-exp_$(date +%Y%m%d_%H%M%S)}"
TASK="${TASK:-Solve the given problem.}"
EPISODES="${EPISODES:-10}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"   # set to "1" to persist full message history
# StepGame auto-mode knobs (used when TASK starts with "stepgame")
STEPGAME_SPLIT="${STEPGAME_SPLIT:-validation}"
STEPGAME_SEED="${STEPGAME_SEED:-0}"
STEPGAME_SHUFFLE="${STEPGAME_SHUFFLE:-1}"

# ─── LLM provider (override via environment) ─────────────────────────────────
# This repo supports multiple providers via LLM_PROVIDER:
#   - openai (default): requires OPENAI_API_KEY (optional OPENAI_BASE_URL)
#   - anthropic: requires ANTHROPIC_API_KEY
#   - gemini: requires GEMINI_API_KEY (or GOOGLE_API_KEY)
LLM_PROVIDER="${LLM_PROVIDER:-openai}"

# Export to ensure child process sees them (keys should be provided by caller env)
export LLM_PROVIDER
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

# ─── Build command ────────────────────────────────────────────────────────────
CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "$TASK"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment : $EXPERIMENT"
echo "  Task       : $TASK"
echo "  Episodes   : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
echo "  LLM provider: ${LLM_PROVIDER}"
if [[ -n "${MODEL_ID:-}" ]]; then
    echo "  Model ID   : ${MODEL_ID}"
fi
if [[ "${LLM_PROVIDER}" == "openai" && -n "${OPENAI_BASE_URL:-}" ]]; then
    echo "  Base URL   : ${OPENAI_BASE_URL}"
fi
if [[ "$TASK" == stepgame* ]]; then
    echo "  StepGame split: ${STEPGAME_SPLIT} (or suffix in TASK like stepgame:test)"
    echo "  StepGame seed : ${STEPGAME_SEED}"
    echo "  StepGame shuffle: ${STEPGAME_SHUFFLE}"
fi
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
