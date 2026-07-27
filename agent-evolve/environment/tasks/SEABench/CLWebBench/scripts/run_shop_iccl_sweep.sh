#!/usr/bin/env bash

set -euo pipefail

SERVER_URL="${SERVER_URL:-http://127.0.0.1:5001}"
SERVER_URLS="${SERVER_URLS:-http://127.0.0.1:5021,http://127.0.0.1:5022,http://127.0.0.1:5023,http://127.0.0.1:5024,http://127.0.0.1:5025,http://127.0.0.1:5026,http://127.0.0.1:5027}"
MODEL_KEY="${MODEL_KEY:-deepseek/deepseek-v4-flash}"
MAX_STEPS="${MAX_STEPS:-60}"
HEADLESS="${HEADLESS:-true}"
PARALLEL="${PARALLEL:-true}"
SHUFFLE_SEED="${SHUFFLE_SEED:-11}"
PACK_PREFIX="${PACK_PREFIX:-shop_iccl1_}"
TASK_START_ID="${TASK_START_ID:-1}"
TASK_END_ID="${TASK_END_ID:-137}"
HISTORY_POLICIES="${HISTORY_POLICIES:-iso,k}"
HISTORY_K_VALUES="${HISTORY_K_VALUES:-3,6,9,12,15,18}"
HISTORY_AXTREE_MAX_LINES="${HISTORY_AXTREE_MAX_LINES:-5}"
REWARD_MODE="${REWARD_MODE:-fractional}"
# Memory backend selection. All three strategies share the same sweep
# axis: HISTORY_POLICIES / HISTORY_K_VALUES define (iso, k=N1, k=N2, ...).
# How `k` is interpreted per strategy (default; override via MEMORY_OPTIONS):
#   raw_history     : k = number of full prior trajectories to render
#   rolling_summary : k = buffer_size  (last k task summaries kept FIFO)
#   rag             : k = top_k        (top-k similar tasks retrieved)
# `iso` policy maps to "no memory" for every strategy (returns the
# RawHistoryMemory empty-list path), so iso runs across strategies are
# identical — usually you only need to run one strategy in iso mode and
# can re-use that result downstream. Examples:
#   MEMORY_STRATEGY=rolling_summary HISTORY_POLICIES=k HISTORY_K_VALUES=15,30
#   MEMORY_STRATEGY=rag             HISTORY_POLICIES=k HISTORY_K_VALUES=15,30 \
#       MEMORY_OPTIONS='{"embedding_model":"BAAI/bge-small-en-v1.5"}'
#   MEMORY_STRATEGY=rag MEMORY_OPTIONS='{"top_k":3}'  # override unified k
# (injected_overlap intervention runs use scripts/run_shop_intervention.sh
# instead — task-parallel ISO-validate-style runner.)
MEMORY_STRATEGY="${MEMORY_STRATEGY:-raw_history}"
if [[ -z "${MEMORY_OPTIONS:-}" ]]; then
  MEMORY_OPTIONS='{}'
fi
RUN_NAME="${RUN_NAME:-shop-iccl-sweep-${TASK_START_ID}-${TASK_END_ID}}"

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

PARALLEL_NORMALIZED="$(printf '%s' "${PARALLEL}" | tr '[:upper:]' '[:lower:]')"

case "${PARALLEL_NORMALIZED}" in
  true|1|yes|y)
    PARALLEL_FLAG="--parallel"
    ;;
  false|0|no|n)
    PARALLEL_FLAG="--no-parallel"
    ;;
  *)
    echo "Invalid PARALLEL value: ${PARALLEL}. Use true/false." >&2
    exit 1
    ;;
esac

if [[ "${PARALLEL_NORMALIZED}" == "true" || "${PARALLEL_NORMALIZED}" == "1" || "${PARALLEL_NORMALIZED}" == "yes" || "${PARALLEL_NORMALIZED}" == "y" ]]; then
  if [[ -z "${SERVER_URLS}" ]]; then
    if [[ "${SERVER_URL}" =~ ^(https?://)([^:/]+):([0-9]+)$ ]]; then
      SCHEME="${BASH_REMATCH[1]}"
      HOST="${BASH_REMATCH[2]}"
      PORT="${BASH_REMATCH[3]}"
      SERVER_URLS="${SCHEME}${HOST}:${PORT},${SCHEME}${HOST}:$((PORT + 1)),${SCHEME}${HOST}:$((PORT + 2))"
    else
      echo "When PARALLEL=true and SERVER_URLS is empty, SERVER_URL must be http(s)://host:port." >&2
      exit 1
    fi
  fi
fi

ARGS=(
  --server-url "${SERVER_URL}"
  --env shopping
  --pack-prefix "${PACK_PREFIX}"
  --start-id "${TASK_START_ID}"
  --end-id "${TASK_END_ID}"
  --model-key "${MODEL_KEY}"
  --max-steps "${MAX_STEPS}"
  "${HEADLESS_FLAG}"
  "${PARALLEL_FLAG}"
  --shuffle-seed "${SHUFFLE_SEED}"
  --history-policies "${HISTORY_POLICIES}"
  --history-k-values "${HISTORY_K_VALUES}"
  --history-axtree-max-lines "${HISTORY_AXTREE_MAX_LINES}"
  --reward-mode "${REWARD_MODE}"
  --memory-strategy "${MEMORY_STRATEGY}"
  --memory-options "${MEMORY_OPTIONS}"
  --run-name "${RUN_NAME}"
)

if [[ -n "${SERVER_URLS}" ]]; then
  ARGS+=(--server-urls "${SERVER_URLS}")
fi

python -m cwb.agentlab.run_iccl_sweep "${ARGS[@]}"
