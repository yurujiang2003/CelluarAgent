#!/usr/bin/env bash
# run_example.sh — Template for adding a new environment.
#
# Copy this file to run_<your_env>.sh and customise:
#   1. Set TASK to your environment's registered name (e.g. "mathqa").
#   2. Export any environment-specific env vars your resolver reads.
#   3. Tweak EPISODES / EVOLVE_EVERY to taste.
#
# Before running, make sure you have:
#   a. Created environment/tasks/<your_env>/ with env.py, tool_library.py, runtime.py
#   b. Added one register() call in environment/tasks/registry.py::_auto_register
#
# Usage:
#   bash example/run_<your_env>.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters ────────────────────────────────────────────────────
TASK="${TASK:-your_env_name}"                               # <-- change this
EXPERIMENT="${EXPERIMENT:-${TASK}_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-10}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

# ─── Environment-specific knobs (export so Python sees them) ──────────────────
# export YOUR_ENV_SPLIT="${YOUR_ENV_SPLIT:-validation}"
# export YOUR_ENV_SEED="${YOUR_ENV_SEED:-0}"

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
    --task "$TASK"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment  : $EXPERIMENT"
echo "  Task        : $TASK"
echo "  Episodes    : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
echo "  LLM provider: ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID    : ${MODEL_ID}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
