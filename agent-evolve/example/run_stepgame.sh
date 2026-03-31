#!/usr/bin/env bash
# run_stepgame.sh — Run an evolve experiment on the StepGame environment.
#
# Usage:
#   bash example/run_stepgame.sh
#   EPISODES=20 EVOLVE_EVERY=5 bash example/run_stepgame.sh
#   STEPGAME_SPLIT=test STEPGAME_SEED=42 bash example/run_stepgame.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters ────────────────────────────────────────────────────
EXPERIMENT="${EXPERIMENT:-stepgame_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-10}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-50}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

# ─── StepGame-specific knobs ──────────────────────────────────────────────────
export STEPGAME_SPLIT="${STEPGAME_SPLIT:-validation}"
export STEPGAME_SEED="${STEPGAME_SEED:-0}"
export STEPGAME_SHUFFLE="${STEPGAME_SHUFFLE:-1}"
export STEPGAME_VAL_SPLIT="${STEPGAME_VAL_SPLIT:-validation}"
export STEPGAME_VAL_TASKS="${STEPGAME_VAL_TASKS:-20}"

# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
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
    --task "stepgame"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
    --max-turns "$MAX_TURNS"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment  : $EXPERIMENT"
echo "  Task        : stepgame"
echo "  Episodes    : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
echo "  Max turns   : $MAX_TURNS"
echo "  LLM provider: ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID    : ${MODEL_ID}"
echo "  ── StepGame ──"
echo "  Split       : ${STEPGAME_SPLIT}"
echo "  Seed        : ${STEPGAME_SEED}"
echo "  Shuffle     : ${STEPGAME_SHUFFLE}"
echo "  Val split   : ${STEPGAME_VAL_SPLIT}"
echo "  Val tasks   : ${STEPGAME_VAL_TASKS}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
