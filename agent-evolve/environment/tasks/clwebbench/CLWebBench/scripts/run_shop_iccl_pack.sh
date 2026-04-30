#!/usr/bin/env bash

set -euo pipefail

SERVER_URL="${SERVER_URL:-http://127.0.0.1:5001}"
MODEL_KEY="${MODEL_KEY:-google/gemini-3-flash-preview}"
MAX_STEPS="${MAX_STEPS:-40}"
HEADLESS="${HEADLESS:-true}"
SHUFFLE_SEED="${SHUFFLE_SEED:-11}"
PACK_PREFIX="${PACK_PREFIX:-shop_iccl1_}"
HISTORY_POLICY="${HISTORY_POLICY:-iso}"
HISTORY_K="${HISTORY_K:-10}"
HISTORY_AXTREE_MAX_LINES="${HISTORY_AXTREE_MAX_LINES:-10}"
REWARD_MODE="${REWARD_MODE:-fractional}"
WCR_WINDOW="${WCR_WINDOW:-5}"
RUN_NAME="${RUN_NAME:-shop-iccl-iso}"

HEADLESS_NORMALIZED="$(printf '%s' "${HEADLESS}" | tr '[:upper:]' '[:lower:]')"

case "${HEADLESS_NORMALIZED}" in
  true|1|yes|y)
    HEADLESS_FLAG="--headless"
    ;;
  false|0|no|n)
    HEADLESS_FLAG="--no-headless"
    ;;
  *)
    echo "Invalid HEADLESS value: ${HEADLESS}. Use true/false." >&2
    exit 1
    ;;
esac

ARGS=(
  --server-url "${SERVER_URL}"
  --env shopping
  --pack-prefix "${PACK_PREFIX}"
  --model-key "${MODEL_KEY}"
  --max-steps "${MAX_STEPS}"
  "${HEADLESS_FLAG}"
  --shuffle-seed "${SHUFFLE_SEED}"
  --history-policy "${HISTORY_POLICY}"
  --history-k "${HISTORY_K}"
  --history-axtree-max-lines "${HISTORY_AXTREE_MAX_LINES}"
  --reward-mode "${REWARD_MODE}"
  --wcr-window "${WCR_WINDOW}"
)

if [[ -n "${RUN_NAME}" ]]; then
  ARGS+=(--run-name "${RUN_NAME}")
fi

python -m cwb.agentlab.run_iccl_pack "${ARGS[@]}"
