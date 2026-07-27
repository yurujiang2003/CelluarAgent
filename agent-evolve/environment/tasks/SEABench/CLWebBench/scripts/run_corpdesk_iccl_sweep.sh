#!/usr/bin/env bash

set -euo pipefail

SERVER_URL="${SERVER_URL:-http://127.0.0.1:5011}"
SERVER_URLS="${SERVER_URLS:-http://127.0.0.1:5011,http://127.0.0.1:5012,http://127.0.0.1:5013,http://127.0.0.1:5014,http://127.0.0.1:5015,http://127.0.0.1:5016,http://127.0.0.1:5017}"
MODEL_KEY="${MODEL_KEY:-qwen/qwen3.5-35b-a3b}"
MAX_STEPS="${MAX_STEPS:-60}"
HEADLESS="${HEADLESS:-true}"
PARALLEL="${PARALLEL:-true}"
SHUFFLE_SEED="${SHUFFLE_SEED:-11}"
PACK_PREFIX="${PACK_PREFIX:-corpdesk_v1_}"
TASK_START_ID="${TASK_START_ID:-1}"
TASK_END_ID="${TASK_END_ID:-132}"
HISTORY_POLICIES="${HISTORY_POLICIES:-iso,k}"
HISTORY_K_VALUES="${HISTORY_K_VALUES:-5,10,15,20,25,30}"
HISTORY_AXTREE_MAX_LINES="${HISTORY_AXTREE_MAX_LINES:-5}"
REWARD_MODE="${REWARD_MODE:-fractional}"
# Memory backend selection. All three strategies share the same sweep
# axis: HISTORY_POLICIES / HISTORY_K_VALUES define (iso, k=N1, k=N2, ...).
# How `k` is interpreted per strategy (default; override via MEMORY_OPTIONS):
#   raw_history     : k = number of full prior trajectories to render
#   rolling_summary : k = buffer_size  (last k task summaries kept FIFO)
#   rag             : k = top_k        (top-k similar tasks retrieved)
#   difficulty_gated_rag:
#                     k = top_k        (only when the gate labels the task hard;
#                                       takes the cell's history_k from HISTORY_K_VALUES)
# `iso` policy maps to "no memory" for every strategy (returns the
# RawHistoryMemory empty-list path), so iso runs across strategies are
# identical — usually you only need to run one strategy in iso mode and
# can re-use that result downstream. Examples:
#   MEMORY_STRATEGY=rolling_summary HISTORY_POLICIES=k HISTORY_K_VALUES=15,30
#   MEMORY_STRATEGY=rag             HISTORY_POLICIES=k HISTORY_K_VALUES=15,30 \
#       MEMORY_OPTIONS='{"embedding_model":"BAAI/bge-small-en-v1.5"}'
#   MEMORY_STRATEGY=difficulty_gated_rag HISTORY_POLICIES=k HISTORY_K_VALUES=3,15,30 \
#       MEMORY_OPTIONS='{"embedding_model":"BAAI/bge-small-en-v1.5","gate_max_tokens":4000,"gate_retries":1}'
#   MEMORY_STRATEGY=rag MEMORY_OPTIONS='{"top_k":3}'  # override unified k
# (injected_overlap intervention runs use scripts/run_corpdesk_intervention.sh
# instead — task-parallel ISO-validate-style runner.)
MEMORY_STRATEGY="${MEMORY_STRATEGY:-raw_history}"
if [[ -z "${MEMORY_OPTIONS:-}" ]]; then
  if [[ "${MEMORY_STRATEGY}" == "difficulty_gated_rag" ]]; then
    MEMORY_OPTIONS='{"gate_max_tokens":4000,"gate_retries":1}'
  else
    MEMORY_OPTIONS='{}'
  fi
fi
RUN_NAME="${RUN_NAME:-corpdesk-iccl-sweep-${TASK_START_ID}-${TASK_END_ID}}"

trim() {
  local s="${1-}"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "${s}"
}

HISTORY_POLICIES_ARR=()
HISTORY_K_VALUES_ARR=()

IFS=',' read -r -a _policy_parts <<< "${HISTORY_POLICIES}"
for part in "${_policy_parts[@]}"; do
  v="$(trim "${part}")"
  [[ -z "${v}" ]] && continue
  HISTORY_POLICIES_ARR+=("$(printf '%s' "${v}" | tr '[:upper:]' '[:lower:]')")
done

IFS=',' read -r -a _k_parts <<< "${HISTORY_K_VALUES}"
for part in "${_k_parts[@]}"; do
  v="$(trim "${part}")"
  [[ -z "${v}" ]] && continue
  if [[ ! "${v}" =~ ^[0-9]+$ ]]; then
    echo "Invalid integer in HISTORY_K_VALUES: ${v}" >&2
    exit 1
  fi
  HISTORY_K_VALUES_ARR+=("${v}")
done

if [[ ${#HISTORY_POLICIES_ARR[@]} -eq 0 ]]; then
  echo "HISTORY_POLICIES cannot be empty." >&2
  exit 1
fi
if [[ ${#HISTORY_K_VALUES_ARR[@]} -eq 0 ]]; then
  echo "HISTORY_K_VALUES cannot be empty." >&2
  exit 1
fi

RUN_CONFIG_COUNT=0
for policy in "${HISTORY_POLICIES_ARR[@]}"; do
  case "${policy}" in
    iso)
      ((RUN_CONFIG_COUNT += 1))
      ;;
    k)
      ((RUN_CONFIG_COUNT += ${#HISTORY_K_VALUES_ARR[@]}))
      ;;
    full)
      echo "This sweep script no longer includes 'full'. Use HISTORY_POLICIES=iso,k (or iso / k only)." >&2
      exit 1
      ;;
    *)
      echo "Unsupported policy in HISTORY_POLICIES: ${policy}. Supported: iso,k" >&2
      exit 1
      ;;
  esac
done

if [[ ${RUN_CONFIG_COUNT} -eq 0 ]]; then
  echo "No run config resolved from HISTORY_POLICIES/HISTORY_K_VALUES." >&2
  exit 1
fi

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
      GENERATED_URLS=()
      for ((idx = 0; idx < RUN_CONFIG_COUNT; idx += 1)); do
        GENERATED_URLS+=("${SCHEME}${HOST}:$((PORT + idx))")
      done
      SERVER_URLS="$(IFS=,; echo "${GENERATED_URLS[*]}")"
    else
      echo "When PARALLEL=true and SERVER_URLS is empty, SERVER_URL must be http(s)://host:port." >&2
      exit 1
    fi
  fi
fi

ARGS=(
  --server-url "${SERVER_URL}"
  --env corpdesk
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
