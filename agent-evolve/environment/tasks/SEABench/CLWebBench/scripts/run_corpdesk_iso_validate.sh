#!/usr/bin/env bash

set -euo pipefail

SERVER_URL="${SERVER_URL:-http://127.0.0.1:5000}"
SERVER_URLS="${SERVER_URLS:-http://127.0.0.1:5000,http://127.0.0.1:5001,http://127.0.0.1:5002,http://127.0.0.1:5003,http://127.0.0.1:5004,http://127.0.0.1:5005}"
WORKERS="${WORKERS:-6}"
ENV_NAME="${ENV_NAME:-corpdesk}"
PACK_PREFIX="${PACK_PREFIX:-corpdesk_v1_}"
TASK_START_ID="${TASK_START_ID:-1}"
TASK_END_ID="${TASK_END_ID:-30}"
MODEL_KEY="${MODEL_KEY:-qwen/qwen3.5-35b-a3b}"
MAX_STEPS="${MAX_STEPS:-60}"
HEADLESS="${HEADLESS:-true}"
SHUFFLE_SEED="${SHUFFLE_SEED:--1}"
HISTORY_AXTREE_MAX_LINES="${HISTORY_AXTREE_MAX_LINES:-10}"
REWARD_MODE="${REWARD_MODE:-fractional}"
WCR_WINDOW="${WCR_WINDOW:-5}"
RUN_NAME="${RUN_NAME:-corpdesk-iso-validate-${TASK_START_ID}-${TASK_END_ID}}"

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

python -m cwb.agentlab.run_iso_validate \
  --server-url "${SERVER_URL}" \
  --server-urls "${SERVER_URLS}" \
  --workers "${WORKERS}" \
  --env "${ENV_NAME}" \
  --pack-prefix "${PACK_PREFIX}" \
  --start-id "${TASK_START_ID}" \
  --end-id "${TASK_END_ID}" \
  --model-key "${MODEL_KEY}" \
  --max-steps "${MAX_STEPS}" \
  "${HEADLESS_FLAG}" \
  --shuffle-seed "${SHUFFLE_SEED}" \
  --history-axtree-max-lines "${HISTORY_AXTREE_MAX_LINES}" \
  --reward-mode "${REWARD_MODE}" \
  --wcr-window "${WCR_WINDOW}" \
  --run-name "${RUN_NAME}"
