#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_EVOLVE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ─── Normalize proxy env vars (httpx requires an explicit, known scheme) ──────
# httpx (used by the openai SDK) rejects a bare `socks://` URL with
# "Unknown scheme for proxy URL", which kills every worker at client
# construction. Mirrors the IFBench launchers.
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# The CorpDesk Flask server and BrowserGym both talk to 127.0.0.1, so local
# traffic must bypass any proxy. Without this, `requests` tries to reach the
# local server through the SOCKS proxy and dies with
# "Missing dependencies for SOCKS support."
for _nv in no_proxy NO_PROXY; do
  _cur="${!_nv:-}"
  case ",${_cur}," in
    *",127.0.0.1,"*) ;;
    *) export "$_nv"="${_cur:+${_cur},}127.0.0.1,localhost,::1" ;;
  esac
done
SEABENCH_ROOT="${AGENT_EVOLVE_ROOT}/environment/tasks/SEABench/CLWebBench"
PYTHON_BIN="${PYTHON_BIN:-python3}"

PHASE="${PHASE:-train-eval}"
VARIANTS="${VARIANTS:-no_sense,no_world_model,no_decide,no_value,no_swdv}"
MODELS="${MODELS:-openrouter/deepseek/deepseek-v3.2,openrouter/z-ai/glm-5.1}"
EPISODES="${EPISODES:-100}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
TRAIN_START="${TRAIN_START:-1}"
TRAIN_END="${TRAIN_END:-$((TRAIN_START + EPISODES - 1))}"
EVAL_START="${EVAL_START:-101}"
EVAL_END="${EVAL_END:-132}"
BASE_PORT="${BASE_PORT:-5001}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SNAPSHOT_STRIDE="${SNAPSHOT_STRIDE:-1}"
MAX_STEPS="${MAX_STEPS:-40}"
MAX_TOOL_TURNS="${MAX_TOOL_TURNS:-10}"
AVG_STEP_TIMEOUT="${AVG_STEP_TIMEOUT:-180}"
TASK_RETRIES="${TASK_RETRIES:-3}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
HEADLESS="${HEADLESS:-1}"

LOG_ROOT="${LOG_ROOT:-${AGENT_EVOLVE_ROOT}/ablation_logs/seabench/${RUN_ID}}"
MONITOR_ROOT="${MONITOR_ROOT:-${AGENT_EVOLVE_ROOT}/monitor}"
AGENTLAB_ROOT="${AGENTLAB_ROOT:-${LOG_ROOT}/agentlab}"

usage() {
  cat <<'EOF'
Usage:
  bash run_corpdesk_swdv_ablation.sh setup
  bash run_corpdesk_swdv_ablation.sh [variant ...]

Variants:
  swdv (full SWDV baseline) no_sense no_world_model no_decide no_value no_swdv

The default runs five ablations for both configured models through training
and snapshot evaluation (10 isolated runs total). Add the `swdv` baseline
explicitly when you need the full-SWDV arm (e.g. SWDV vs no_swdv comparison).
Configuration is via environment variables, for example:

  PHASE=train MAX_PARALLEL=4 OPENROUTER_API_KEY=... \
    bash run_corpdesk_swdv_ablation.sh no_sense no_value

  PHASE=eval RUN_ID=20260727-120000 MODELS=openrouter/deepseek/deepseek-v3.2 \
    bash run_corpdesk_swdv_ablation.sh no_sense

Important variables:
  PHASE=train|eval|train-eval  MODELS=model-a,model-b  RUN_ID=...
  EPISODES=100 EVOLVE_EVERY=5 MAX_PARALLEL=1 BASE_PORT=5001
  TRAIN_START=1 TRAIN_END=100 EVAL_START=101 EVAL_END=132

Defaults:
  variants: no_sense no_world_model no_decide no_value no_swdv
            (the `swdv` full-SWDV baseline is opt-in, pass it explicitly)
  models  : deepseek/deepseek-v3.2 (reasoning disabled), z-ai/glm-5.1
EOF
}

setup_environment() {
  "${PYTHON_BIN}" -m pip install -e "${SEABENCH_ROOT}[browsergym]"
  "${PYTHON_BIN}" -m pip install \
    "agentlab==0.4.2" "browsergym-core==0.10.2" \
    openai python-dotenv pandas tenacity
  "${PYTHON_BIN}" -m playwright install chromium
}

if [[ "${1:-}" == "setup" ]]; then
  setup_environment
  exit 0
fi
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi
if [[ "$#" -gt 0 ]]; then
  VARIANTS="$*"
fi
VARIANTS="${VARIANTS//,/ }"
MODELS="${MODELS//,/ }"

# Backward-compatible single-model override.
if [[ -n "${MODEL_KEY:-}" ]]; then
  MODELS="${MODEL_KEY}"
fi

case "${PHASE}" in
  train|eval|train-eval) ;;
  *) echo "Invalid PHASE=${PHASE}; expected train, eval, or train-eval." >&2; exit 2 ;;
esac

valid_variant() {
  case "$1" in
    swdv|no_sense|no_world_model|no_decide|no_value|no_swdv) return 0 ;;
    *) return 1 ;;
  esac
}

for variant in ${VARIANTS}; do
  if ! valid_variant "${variant}"; then
    echo "Unknown variant: ${variant}" >&2
    exit 2
  fi
done

needs_openrouter=0
for model_key in ${MODELS}; do
  if [[ "${model_key}" == openrouter/* || "${model_key}" == */* ]]; then
    needs_openrouter=1
  fi
done
if [[ "${needs_openrouter}" == "1" && -z "${OPENROUTER_API_KEY:-}" ]]; then
  if [[ ! -t 0 ]]; then
    echo "OPENROUTER_API_KEY is required for the configured models." >&2
    exit 2
  fi
  read -r -s -p "OpenRouter API key: " OPENROUTER_API_KEY
  echo
  export OPENROUTER_API_KEY
fi

# CelluarAgent's OpenRouter adapter maps this to reasoning.enabled=false.
# Keep GLM unchanged; the requested no-thinking override applies to DeepSeek.
export LLM_REASONING_DISABLED_MODELS="${LLM_REASONING_DISABLED_MODELS:-deepseek/deepseek-v3.2}"

export CELLUAR_AGENT_ROOT="${AGENT_EVOLVE_ROOT}"
export PYTHONPATH="${SEABENCH_ROOT}:${AGENT_EVOLVE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${LOG_ROOT}" "${MONITOR_ROOT}" "${AGENTLAB_ROOT}"

if ! "${PYTHON_BIN}" -c 'import agentlab, bgym, flask, openai, pandas, yaml' >/dev/null 2>&1; then
  echo "Missing SEABench dependencies. Run: bash $0 setup" >&2
  exit 2
fi

wait_for_server() {
  local url="$1"
  local attempt
  for attempt in $(seq 1 60); do
    if "${PYTHON_BIN}" -c \
      'import sys,urllib.request; urllib.request.urlopen(sys.argv[1], timeout=1).read(1)' \
      "${url}" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Server did not become ready: ${url}" >&2
  return 1
}

model_tag() {
  local model_key="$1"
  printf '%s' "${model_key#openrouter/}" | tr '/_:' '---' | tr '[:upper:]' '[:lower:]'
}

experiment_name() {
  local variant="$1"
  local model_key="$2"
  printf 'seabench-corpdesk-%s-%s-%s' "${variant//_/-}" "$(model_tag "${model_key}")" "${RUN_ID}"
}

run_variant() (
  set -Eeuo pipefail
  local variant="$1"
  local model_key="$2"
  local port="$3"
  local experiment
  local run_dir
  local server_pid=""
  local headless_arg="--headless"
  local job_tag

  experiment="$(experiment_name "${variant}" "${model_key}")"
  run_dir="${MONITOR_ROOT}/${experiment}"
  job_tag="${variant}.$(model_tag "${model_key}")"
  [[ "${HEADLESS}" == "0" ]] && headless_arg="--no-headless"

  cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
      kill "${server_pid}" 2>/dev/null || true
      wait "${server_pid}" 2>/dev/null || true
    fi
  }
  trap cleanup EXIT INT TERM

  "${PYTHON_BIN}" -m cwb.server.cli --port "${port}" \
    >"${LOG_ROOT}/${job_tag}.server.log" 2>&1 &
  server_pid=$!
  sleep 1
  if ! kill -0 "${server_pid}" 2>/dev/null; then
    echo "${job_tag}: server failed to bind port ${port}; see ${LOG_ROOT}/${job_tag}.server.log" >&2
    return 1
  fi
  wait_for_server "http://127.0.0.1:${port}/"

  if [[ "${PHASE}" == "train" || "${PHASE}" == "train-eval" ]]; then
    "${PYTHON_BIN}" -m cwb.agentlab.run_corpdesk_ablation_evolve \
      --server-url "http://127.0.0.1:${port}" \
      --model-key "${model_key}" \
      --ablation "${variant}" \
      --start-index "${TRAIN_START}" \
      --end-index "${TRAIN_END}" \
      --evolve-every "${EVOLVE_EVERY}" \
      --experiment "${experiment}" \
      --celluar-agent-root "${AGENT_EVOLVE_ROOT}" \
      --monitor-root "${MONITOR_ROOT}" \
      --exp-root "${AGENTLAB_ROOT}/$(model_tag "${model_key}")/${variant}/train" \
      --max-steps "${MAX_STEPS}" \
      --max-tool-turns "${MAX_TOOL_TURNS}" \
      --avg-step-timeout "${AVG_STEP_TIMEOUT}" \
      --task-retries "${TASK_RETRIES}" \
      "${headless_arg}" \
      >"${LOG_ROOT}/${job_tag}.train.log" 2>&1

    train_count=$((TRAIN_END - TRAIN_START + 1))
    expected_snapshots=$((1 + train_count / EVOLVE_EVERY))
    inventory_count=$(find "${run_dir}/skill_snapshots" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')
    skill_dir_count=$(find "${run_dir}/skill_files" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
    if [[ "${inventory_count}" -ne "${expected_snapshots}" || "${skill_dir_count}" -ne "${expected_snapshots}" ]]; then
      echo "${job_tag}: expected ${expected_snapshots} snapshots, got inventory=${inventory_count}, skill_files=${skill_dir_count}" >&2
      return 1
    fi
  fi

  if [[ "${PHASE}" == "eval" || "${PHASE}" == "train-eval" ]]; then
    if [[ ! -d "${run_dir}/skill_files" ]]; then
      echo "Missing trained snapshots: ${run_dir}/skill_files" >&2
      return 1
    fi
    eval_root="${run_dir}/snapshot_tests/corpdesk-${EVAL_START}-${EVAL_END}"
    "${PYTHON_BIN}" -m cwb.agentlab.run_corpdesk_snapshot_sweep \
      --server-url "http://127.0.0.1:${port}" \
      --model-key "${model_key}" \
      --ablation "${variant}" \
      --skill-files-root "${run_dir}/skill_files" \
      --start-index "${EVAL_START}" \
      --end-index "${EVAL_END}" \
      --snapshot-stride "${SNAPSHOT_STRIDE}" \
      --celluar-agent-root "${AGENT_EVOLVE_ROOT}" \
      --exp-root "${eval_root}" \
      --max-steps "${MAX_STEPS}" \
      --max-tool-turns "${MAX_TOOL_TURNS}" \
      --avg-step-timeout "${AVG_STEP_TIMEOUT}" \
      "${headless_arg}" \
      >"${LOG_ROOT}/${job_tag}.eval.log" 2>&1
    "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_corpdesk_snapshots.py" "${eval_root}" \
      >"${LOG_ROOT}/${job_tag}.summary.log" 2>&1
  fi

  echo "${job_tag}: complete -> ${run_dir}"
)

echo "Run ID       : ${RUN_ID}"
echo "Phase        : ${PHASE}"
echo "Variants     : ${VARIANTS}"
echo "Models       : ${MODELS}"
echo "DeepSeek CoT : disabled"
echo "Parallelism  : ${MAX_PARALLEL}"
echo "Logs         : ${LOG_ROOT}"
echo "Monitor root : ${MONITOR_ROOT}"

pids=()
index=0
for model_key in ${MODELS}; do
  for variant in ${VARIANTS}; do
    while [[ "$(jobs -pr | wc -l | tr -d ' ')" -ge "${MAX_PARALLEL}" ]]; do
      sleep 2
    done
    port=$((BASE_PORT + index))
    run_variant "${variant}" "${model_key}" "${port}" &
    pids+=("$!")
    index=$((index + 1))
  done
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
exit "${status}"
