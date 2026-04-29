#!/usr/bin/env bash
# run_clwebbench.sh — Run an evolve experiment on the local CLWebBench checkout.
#
# Usage:
#   bash example/run_clwebbench.sh
#   CLWEBBENCH_ENV=corpdesk bash example/run_clwebbench.sh
#   CLWEBBENCH_TASK_ID=shop_iccl1_001 EPISODES=1 bash example/run_clwebbench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

EXPERIMENT="${EXPERIMENT:-clwebbench_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-100}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-10}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

export CLWEBBENCH_ROOT="${CLWEBBENCH_ROOT:-environment/tasks/clwebbench/CLWebBench}"
export CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-shopping}"
export CLWEBBENCH_TASK_ID="${CLWEBBENCH_TASK_ID:-}"
export CLWEBBENCH_SEED="${CLWEBBENCH_SEED:-0}"
export CLWEBBENCH_SHUFFLE="${CLWEBBENCH_SHUFFLE:-1}"
export CLWEBBENCH_REWARD_MODE="${CLWEBBENCH_REWARD_MODE:-binary}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

TASK_ARG="clwebbench:${CLWEBBENCH_ENV}"
if [[ -n "$CLWEBBENCH_TASK_ID" ]]; then
    TASK_ARG="clwebbench:${CLWEBBENCH_TASK_ID}"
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
echo "  ── CLWebBench ──"
echo "  Root        : ${CLWEBBENCH_ROOT}"
echo "  Env         : ${CLWEBBENCH_ENV}"
[[ -n "${CLWEBBENCH_TASK_ID:-}" ]] && echo "  Task ID     : ${CLWEBBENCH_TASK_ID}"
echo "  Seed        : ${CLWEBBENCH_SEED}"
echo "  Shuffle     : ${CLWEBBENCH_SHUFFLE}"
echo "  Reward mode : ${CLWEBBENCH_REWARD_MODE}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
