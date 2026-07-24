#!/usr/bin/env bash
# run_baseline_parallel.sh — Run 3 baseline experiments in parallel with
# project-aligned defaults and OpenRouter direct reflection/backward engines.
#
# Usage:
#   bash example/run_baseline_parallel.sh
#   BASELINE=gepa BENCHMARK=omni_math bash example/run_baseline_parallel.sh
#   BASELINE=textgrad BENCHMARK=terminal_bench MAX_TURNS=60 bash example/run_baseline_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BASELINE="${BASELINE:-textgrad}"
BENCHMARK="${BENCHMARK:-omni_math}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-baseline_logs/${BASELINE}_${BENCHMARK}_${RUN_STAMP}}"
mkdir -p "$LOG_DIR"

case "$BENCHMARK" in
    omni_math) DEFAULT_MAX_TURNS=20 ;;
    terminal_bench) DEFAULT_MAX_TURNS=60 ;;
    swebench) DEFAULT_MAX_TURNS=200 ;;
    clwebbench) DEFAULT_MAX_TURNS=10 ;;
    *)
        echo "Unsupported BENCHMARK=$BENCHMARK"
        exit 1
        ;;
esac

MAX_TURNS="${MAX_TURNS:-$DEFAULT_MAX_TURNS}"
TRAIN_EPISODES="${TRAIN_EPISODES:-8}"
EVAL_EPISODES="${EVAL_EPISODES:-4}"
SEED="${SEED:-42}"
CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-shopping}"

# Match the project's documented runtime budgets.
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export LLM_STREAM="${LLM_STREAM:-1}"
export TEXTGRAD_OPENROUTER_TEMPERATURE="${TEXTGRAD_OPENROUTER_TEMPERATURE:-}"
export GEPA_OPENROUTER_TEMPERATURE="${GEPA_OPENROUTER_TEMPERATURE:-}"
export TEXTGRAD_OPENROUTER_MAX_TOKENS="${TEXTGRAD_OPENROUTER_MAX_TOKENS:-2000}"
export GEPA_OPENROUTER_MAX_TOKENS="${GEPA_OPENROUTER_MAX_TOKENS:-2000}"

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

textgrad_cmd() {
    local model="$1"
    local run_name="$2"
    local -a cmd=(
        python textgrad_repro/run_textgrad_benchmark.py
        --benchmark "$BENCHMARK"
        --backward-engine "openrouter-direct:${model}"
        --train-episodes "$TRAIN_EPISODES"
        --eval-episodes "$EVAL_EPISODES"
        --batch-size "${BATCH_SIZE:-2}"
        --max-steps "${MAX_STEPS:-4}"
        --max-turns "$MAX_TURNS"
        --gradient-memory "${GRADIENT_MEMORY:-2}"
        --validation-revert
        --run-name "$run_name"
        --seed "$SEED"
    )
    if [[ "$BENCHMARK" == "clwebbench" ]]; then
        cmd+=(--clwebbench-env "$CLWEBBENCH_ENV")
    fi
    MODEL_ID="$model" "${cmd[@]}"
}

gepa_cmd() {
    local model="$1"
    local run_name="$2"
    local -a cmd=(
        python gepa_repro/run_gepa_benchmark.py
        --benchmark "$BENCHMARK"
        --reflection-lm "openrouter-direct:${model}"
        --train-episodes "$TRAIN_EPISODES"
        --eval-episodes "$EVAL_EPISODES"
        --max-metric-calls "${MAX_METRIC_CALLS:-48}"
        --reflection-minibatch-size "${REFLECTION_MINIBATCH_SIZE:-2}"
        --max-workers "${MAX_WORKERS:-8}"
        --max-turns "$MAX_TURNS"
        --run-name "$run_name"
        --seed "$SEED"
    )
    if [[ "$BENCHMARK" == "clwebbench" ]]; then
        cmd+=(--clwebbench-env "$CLWEBBENCH_ENV")
    fi
    MODEL_ID="$model" "${cmd[@]}"
}

launch_one() {
    local model="$1"
    local model_tag
    local run_name
    local log_path
    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    run_name="${BENCHMARK}_${BASELINE}_${model_tag}_${RUN_STAMP}"
    log_path="${LOG_DIR}/${run_name}.log"

    echo "Launching ${BASELINE} for ${model}"
    echo "  run_name : ${run_name}"
    echo "  log      : ${log_path}"

    if [[ "$BASELINE" == "textgrad" ]]; then
        (
            textgrad_cmd "$model" "$run_name"
        ) >"$log_path" 2>&1 &
    elif [[ "$BASELINE" == "gepa" ]]; then
        (
            gepa_cmd "$model" "$run_name"
        ) >"$log_path" 2>&1 &
    else
        echo "Unsupported BASELINE=$BASELINE"
        exit 1
    fi

    PIDS+=("$!")
    RUN_NAMES+=("$run_name")
    LOG_PATHS+=("$log_path")
}

PIDS=()
RUN_NAMES=()
LOG_PATHS=()

echo "══════════════════════════════════════════════════════════"
echo "  Baseline        : ${BASELINE}"
echo "  Benchmark       : ${BENCHMARK}"
echo "  Models          : ${MODELS[*]}"
echo "  Train/Eval eps  : ${TRAIN_EPISODES}/${EVAL_EPISODES}"
echo "  Max turns       : ${MAX_TURNS}"
echo "  API temperature : default"
echo "  Main loop toks  : 8000 (project default)"
echo "  Reflection toks : 2000"
echo "  Skill evolve    : 4000 (project default)"
echo "  Eval/action toks: 8000 (project default)"
echo "  Logs            : ${LOG_DIR}"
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
