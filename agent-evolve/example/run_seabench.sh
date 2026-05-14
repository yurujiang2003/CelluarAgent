#!/usr/bin/env bash
# run_seabench.sh — Run an evolve experiment on the local SEABench checkout.
#
# Usage:
#   bash example/run_seabench.sh
#   SEABENCH_ENV=corpdesk bash example/run_seabench.sh
#   SEABENCH_TASK_ID=shop_iccl1_001 EPISODES=1 bash example/run_seabench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

EXPERIMENT="${EXPERIMENT:-seabench_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-100}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-10}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

export SEABENCH_ROOT="${SEABENCH_ROOT:-environment/tasks/SEABench/CLWebBench}"
export SEABENCH_ENV="${SEABENCH_ENV:-shopping}"
export SEABENCH_TASK_ID="${SEABENCH_TASK_ID:-}"
export SEABENCH_SEED="${SEABENCH_SEED:-0}"
export SEABENCH_SHUFFLE="${SEABENCH_SHUFFLE:-1}"
export SEABENCH_REWARD_MODE="${SEABENCH_REWARD_MODE:-binary}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

TASK_ARG="seabench:${SEABENCH_ENV}"
if [[ -n "$SEABENCH_TASK_ID" ]]; then
    TASK_ARG="seabench:${SEABENCH_TASK_ID}"
fi

CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "$TASK_ARG"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
    --max-turns "$MAX_TURNS"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment  : $EXPERIMENT"
echo "  Task        : $TASK_ARG"
echo "  Episodes    : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
echo "  Max turns   : $MAX_TURNS"
echo "  LLM provider: ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID    : ${MODEL_ID}"
echo "  ── SEABench ──"
echo "  Root        : ${SEABENCH_ROOT}"
echo "  Env         : ${SEABENCH_ENV}"
[[ -n "${SEABENCH_TASK_ID:-}" ]] && echo "  Task ID     : ${SEABENCH_TASK_ID}"
echo "  Seed        : ${SEABENCH_SEED}"
echo "  Shuffle     : ${SEABENCH_SHUFFLE}"
echo "  Reward mode : ${SEABENCH_REWARD_MODE}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
