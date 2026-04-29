#!/usr/bin/env bash
# run_gepa.sh — One-click GEPA launcher for Omni-MATH on agent-evolve.
#
# Usage:
#   bash gepa_repro/run_gepa.sh
#   ENV_FILE=.env bash gepa_repro/run_gepa.sh
#   TRAIN_EPISODES=20 EVAL_EPISODES=50 MAX_METRIC_CALLS=48 bash gepa_repro/run_gepa.sh
#
# Notes:
#   - This script is fixed to BENCHMARK=omni_math.
#   - It launches qwen, deepseek, and glm in parallel.
#   - Put your real OpenRouter key in ENV_FILE or export OPENAI_API_KEY first.
set -euo pipefail
OPENAI_API_KEY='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'
cd "$(dirname "$0")/.."
BENCHMARK="omni_math"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-baseline_logs/gepa_${BENCHMARK}_${RUN_STAMP}}"
ENV_FILE="${ENV_FILE:-.env}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-gepa_repro}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
AUTO_SETUP_CONDA="${AUTO_SETUP_CONDA:-1}"
mkdir -p "$LOG_DIR"

# Optional env file load for local one-click usage.
if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

ensure_conda_env() {
    if [[ "$AUTO_SETUP_CONDA" != "1" ]]; then
        return 0
    fi

    if ! command -v conda >/dev/null 2>&1; then
        echo "ERROR: conda is not available on PATH."
        echo "Install Conda/Mambaforge first, or run with AUTO_SETUP_CONDA=0 inside a prepared environment."
        exit 1
    fi

    if ! conda env list | awk '{print $1}' | grep -Fxq "$CONDA_ENV_NAME"; then
        echo "Creating conda env: $CONDA_ENV_NAME (python=$PYTHON_VERSION)"
        conda create -y -n "$CONDA_ENV_NAME" "python=$PYTHON_VERSION"
    fi

    echo "Installing Python dependencies into conda env: $CONDA_ENV_NAME"
    conda run -n "$CONDA_ENV_NAME" python -m pip install --upgrade pip
    conda run -n "$CONDA_ENV_NAME" python -m pip install -r requirements.txt
    conda run -n "$CONDA_ENV_NAME" python -m pip install -e ../gepa[full]
}

run_in_env() {
    if [[ "$AUTO_SETUP_CONDA" == "1" ]]; then
        conda run -n "$CONDA_ENV_NAME" "$@"
    else
        "$@"
    fi
}

# GEPA / OpenRouter runtime environment.
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENROUTER_HTTP_REFERER="${OPENROUTER_HTTP_REFERER:-}"
export OPENROUTER_X_TITLE="${OPENROUTER_X_TITLE:-CelluarAgent GEPA}"
export OPENAI_EXTRA_BODY="${OPENAI_EXTRA_BODY:-}"
export LLM_STREAM="${LLM_STREAM:-1}"
export GEPA_OPENROUTER_TEMPERATURE="${GEPA_OPENROUTER_TEMPERATURE:-}"
export GEPA_OPENROUTER_MAX_TOKENS="${GEPA_OPENROUTER_MAX_TOKENS:-2000}"
export LLM_REASONING_DISABLED_MODELS="${LLM_REASONING_DISABLED_MODELS:-}"
export OPENROUTER_REASONING_MAX_TOKENS="${OPENROUTER_REASONING_MAX_TOKENS:-}"
export OPENROUTER_REASONING_EFFORT="${OPENROUTER_REASONING_EFFORT:-}"
export OPENROUTER_REASONING_EXCLUDE="${OPENROUTER_REASONING_EXCLUDE:-}"

if [[ -z "$OPENAI_API_KEY" ]]; then
    echo "ERROR: OPENAI_API_KEY is required."
    echo "Set it in $ENV_FILE or export it before running."
    exit 1
fi

if [[ "$OPENAI_API_KEY" == *"你的"* || "$OPENAI_API_KEY" == *"sk-or-v1_key"* ]]; then
    echo "ERROR: OPENAI_API_KEY still looks like a placeholder."
    echo "Please replace it with your real OpenRouter key."
    exit 1
fi

ensure_conda_env

# Keep Omni-MATH materials aligned with the project scripts.
export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" && -d "environment/tasks/omni_math/dataset" ]]; then
    export OMNI_MATH_LOCAL_DATASET="environment/tasks/omni_math/dataset"
fi

TRAIN_EPISODES="${TRAIN_EPISODES:-8}"
EVAL_EPISODES="${EVAL_EPISODES:-50}"
MAX_METRIC_CALLS="${MAX_METRIC_CALLS:-48}"
REFLECTION_MINIBATCH_SIZE="${REFLECTION_MINIBATCH_SIZE:-2}"
MAX_WORKERS="${MAX_WORKERS:-8}"
MAX_TURNS="${MAX_TURNS:-20}"
SEED="${SEED:-42}"

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

launch_one() {
    local model="$1"
    local model_tag run_name log_path

    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    run_name="${BENCHMARK}_gepa_${model_tag}_${RUN_STAMP}"
    log_path="${LOG_DIR}/${run_name}.log"

    echo "Launching GEPA for ${model}"
    echo "  run_name : ${run_name}"
    echo "  log      : ${log_path}"

    (
        MODEL_ID="$model" \
        GEPA_OPENROUTER_MODEL="$model" \
        run_in_env python gepa_repro/run_gepa_benchmark.py \
            --benchmark "$BENCHMARK" \
            --reflection-lm "openrouter-direct:${model}" \
            --train-episodes "$TRAIN_EPISODES" \
            --eval-episodes "$EVAL_EPISODES" \
            --max-metric-calls "$MAX_METRIC_CALLS" \
            --reflection-minibatch-size "$REFLECTION_MINIBATCH_SIZE" \
            --max-workers "$MAX_WORKERS" \
            --max-turns "$MAX_TURNS" \
            --run-name "$run_name" \
            --seed "$SEED"
    ) >"$log_path" 2>&1 &

    PIDS+=("$!")
    RUN_NAMES+=("$run_name")
    LOG_PATHS+=("$log_path")
}

PIDS=()
RUN_NAMES=()
LOG_PATHS=()

echo "══════════════════════════════════════════════════════════"
echo "  Baseline            : GEPA"
echo "  Benchmark           : ${BENCHMARK}"
echo "  Models              : ${MODELS[*]}"
echo "  Train/Eval episodes : ${TRAIN_EPISODES}/${EVAL_EPISODES}"
echo "  Max metric calls    : ${MAX_METRIC_CALLS}"
echo "  Reflection batch    : ${REFLECTION_MINIBATCH_SIZE}"
echo "  Max workers         : ${MAX_WORKERS}"
echo "  Max turns           : ${MAX_TURNS}"
echo "  Reflection tokens   : ${GEPA_OPENROUTER_MAX_TOKENS}"
echo "  Env file            : ${ENV_FILE}"
echo "  Conda env           : ${CONDA_ENV_NAME} (auto_setup=${AUTO_SETUP_CONDA})"
echo "  Logs                : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

for model in "${MODELS[@]}"; do
    launch_one "$model"
done

status=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[OK]   ${RUN_NAMES[$i]}"
    else
        echo "[FAIL] ${RUN_NAMES[$i]}  log=${LOG_PATHS[$i]}"
        status=1
    fi
done

echo ""
echo "Finished. Logs are in ${LOG_DIR}"
exit "$status"
