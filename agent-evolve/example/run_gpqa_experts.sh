#!/usr/bin/env bash
# run_gpqa.sh — Run an evolve experiment on the GPQA environment.
#
# Usage:
#   bash example/run_gpqa.sh
#   EPISODES=5 EVOLVE_EVERY=5 bash example/run_gpqa.sh
#   GPQA_CONFIG=gpqa_main GPQA_SEED=42 bash example/run_gpqa.sh
#   GPQA_LOCAL_DATASET=environment/tasks/gpqa/dataset bash example/run_gpqa.sh
set -euo pipefail
cd "$(dirname "$0")/.."

EXPERIMENT="${EXPERIMENT:-gpqa_main_$(date +%Y%m%d_%H%M%S)}"

EPISODES="${EPISODES:-200}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-10}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

export GPQA_SPLIT="${GPQA_SPLIT:-train}"
export GPQA_SEED="${GPQA_SEED:-0}"
export GPQA_SHUFFLE="${GPQA_SHUFFLE:-1}"
export GPQA_DATASET="${GPQA_DATASET:-Idavidrein/gpqa}"
export GPQA_CONFIG="${GPQA_CONFIG:-gpqa_main}"
export GPQA_LOCAL_DATASET="${GPQA_LOCAL_DATASET:-environment/tasks/gpqa/dataset}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "gpqa"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
    --max-turns "$MAX_TURNS"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment  : $EXPERIMENT"
echo "  Task        : gpqa"
echo "  Episodes    : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
echo "  Max turns   : $MAX_TURNS"
echo "  LLM provider: ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID    : ${MODEL_ID}"
echo "  ── GPQA ──"
echo "  Split       : ${GPQA_SPLIT}"
echo "  Dataset     : ${GPQA_DATASET}"
echo "  Config      : ${GPQA_CONFIG}"
echo "  Seed        : ${GPQA_SEED}"
echo "  Shuffle     : ${GPQA_SHUFFLE}"
[[ -n "${GPQA_LOCAL_DATASET:-}" ]] && echo "  Local data  : ${GPQA_LOCAL_DATASET}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
