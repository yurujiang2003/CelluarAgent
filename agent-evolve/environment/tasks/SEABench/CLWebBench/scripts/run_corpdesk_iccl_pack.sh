#!/usr/bin/env bash

set -euo pipefail

# Single-policy ICCL pack for CorpDesk (mirrors run_shop_iccl_pack.sh + run_corpdesk_iccl_sweep.sh defaults).
SERVER_URL="${SERVER_URL:-http://127.0.0.1:5001}"
MODEL_KEY="${MODEL_KEY:-google/gemini-3-flash-preview}"
MAX_STEPS="${MAX_STEPS:-40}"
HEADLESS="${HEADLESS:-true}"
SHUFFLE_SEED="${SHUFFLE_SEED:-11}"
PACK_PREFIX="${PACK_PREFIX:-corpdesk_v1_}"
if [[ -z "${HISTORY_POLICY:-}" ]]; then
  echo "ERROR: HISTORY_POLICY must be set explicitly (iso | k | full). Refusing to default." >&2
  echo "  Example: HISTORY_POLICY=k HISTORY_K=15 bash $0" >&2
  exit 2
fi
HISTORY_K="${HISTORY_K:-15}"
if [[ "${HISTORY_POLICY}" == "k" && ( -z "${HISTORY_K}" || "${HISTORY_K}" -le 0 ) ]]; then
  echo "ERROR: HISTORY_POLICY=k requires HISTORY_K > 0 (got '${HISTORY_K}')." >&2
  exit 2
fi
HISTORY_AXTREE_MAX_LINES="${HISTORY_AXTREE_MAX_LINES:-10}"
REWARD_MODE="${REWARD_MODE:-fractional}"
WCR_WINDOW="${WCR_WINDOW:-5}"
RUN_NAME="${RUN_NAME:-corpdesk-iccl-pack}"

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
  --env corpdesk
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
