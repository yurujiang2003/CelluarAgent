#!/usr/bin/env bash
# run_fewshots_clwebbench.sh — Run 20 CLWebBench few-shot experiments.
#
# Usage:
#   bash fewshots_repro/run_fewshots_clwebbench.sh
#   REPEATS=20 CLWEBBENCH_ENV=corpdesk bash fewshots_repro/run_fewshots_clwebbench.sh
set -euo pipefail

cd "$(dirname "$0")/.."

BENCHMARK="clwebbench"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
REPEATS="${REPEATS:-20}"
EVAL_EPISODES="${EVAL_EPISODES:-20}"
MAX_TURNS="${MAX_TURNS:-10}"
BASE_SEED="${BASE_SEED:-42}"
LOG_DIR="${LOG_DIR:-baseline_logs/fewshots_${BENCHMARK}_${RUN_STAMP}}"

mkdir -p "$LOG_DIR"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export LLM_STREAM="${LLM_STREAM:-1}"

export CLWEBBENCH_ROOT="${CLWEBBENCH_ROOT:-/Users/yurujiang/Desktop/CLWebBench}"
export CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-corpdesk}"
export CL_TRAIN_SIZE="${CL_TRAIN_SIZE:-50}"
export CL_EVAL_SIZE="${CL_EVAL_SIZE:-20}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is required."
    exit 1
fi

if [[ ! -d "${CLWEBBENCH_ROOT}" ]]; then
    echo "ERROR: CLWEBBENCH_ROOT does not exist: ${CLWEBBENCH_ROOT}"
    exit 1
fi

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

launch_model() {
    local model="$1"
    local model_tag model_log_dir
    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    model_log_dir="${LOG_DIR}/${model_tag}"
    mkdir -p "$model_log_dir"

    (
        export MODEL_ID="$model"
        local model_status=0

        for ((i = 1; i <= REPEATS; i++)); do
            local seed run_name log_path
            seed=$((BASE_SEED + i - 1))
            run_name="${BENCHMARK}_fewshots_${model_tag}_${RUN_STAMP}_run$(printf '%02d' "$i")"
            log_path="${model_log_dir}/${run_name}.log"

            echo "Launching ${model} run ${i}/${REPEATS}"
            echo "  run_name : ${run_name}"
            echo "  seed     : ${seed}"
            echo "  env      : ${CLWEBBENCH_ENV}"
            echo "  log      : ${log_path}"

            if python fewshots_repro/run_fewshots_benchmark.py \
                --benchmark "$BENCHMARK" \
                --clwebbench-env "$CLWEBBENCH_ENV" \
                --cl-train-size "$CL_TRAIN_SIZE" \
                --cl-eval-size "$CL_EVAL_SIZE" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-turns "$MAX_TURNS" \
                --run-name "$run_name" \
                --seed "$seed" \
                >"$log_path" 2>&1; then
                echo "[OK]   ${run_name}"
            else
                echo "[FAIL] ${run_name}  log=${log_path}"
                model_status=1
            fi
            echo ""
        done

        exit "$model_status"
    ) &

    PIDS+=("$!")
    MODEL_NAMES+=("$model")
    MODEL_LOG_DIRS+=("$model_log_dir")
}

echo "══════════════════════════════════════════════════════════"
echo "  Baseline      : fewshots"
echo "  Benchmark     : ${BENCHMARK}"
echo "  Env           : ${CLWEBBENCH_ENV}"
echo "  Models        : ${MODELS[*]}"
echo "  Repeats       : ${REPEATS}"
echo "  Eval episodes : ${EVAL_EPISODES}"
echo "  Max turns     : ${MAX_TURNS}"
echo "  Logs          : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

PIDS=()
MODEL_NAMES=()
MODEL_LOG_DIRS=()

for model in "${MODELS[@]}"; do
    launch_model "$model"
done

status=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[OK]   model=${MODEL_NAMES[$i]}"
    else
        echo "[FAIL] model=${MODEL_NAMES[$i]}  logs=${MODEL_LOG_DIRS[$i]}"
        status=1
    fi
done

echo "Finished. Logs are in ${LOG_DIR}"
exit "$status"
