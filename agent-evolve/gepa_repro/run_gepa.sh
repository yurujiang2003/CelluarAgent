#!/usr/bin/env bash
# run_gepa.sh — Run GEPA on Omni-MATH and CLWebBench with project-aligned defaults.
# For CLWebBench, this launcher uses the direct JSON eval path: the model reads
# one task observation and submits the final JSON state/action directly.
#
# Usage:
#   bash gepa_repro/run_gepa.sh
#   BENCHMARKS="omni_math clwebbench" bash gepa_repro/run_gepa.sh
#   BENCHMARKS="clwebbench" CLWEBBENCH_ENV=corpdesk bash gepa_repro/run_gepa.sh
# CLWebBench notes:
#   - direct JSON eval, not live webpage interaction
#   - reward is computed by CLWebBench's rule-based evaluator from env_step()
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
BENCHMARKS="${BENCHMARKS:-omni_math clwebbench}"
CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-corpdesk}"
CLWEBBENCH_REWARD_MODES="${CLWEBBENCH_REWARD_MODES:-binary fractional}"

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

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is required."
    exit 1
fi

export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" && -d "environment/tasks/omni_math/dataset" ]]; then
    export OMNI_MATH_LOCAL_DATASET="environment/tasks/omni_math/dataset"
fi
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" ]]; then
    export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
fi

export CLWEBBENCH_ROOT="${CLWEBBENCH_ROOT:-environment/tasks/clwebbench/CLWebBench}"

MAX_METRIC_CALLS="${MAX_METRIC_CALLS:-48}"
REFLECTION_MINIBATCH_SIZE="${REFLECTION_MINIBATCH_SIZE:-2}"
MAX_WORKERS="${MAX_WORKERS:-32}"
SEED="${SEED:-42}"

TRAIN_EPISODES_OMNI_MATH="${TRAIN_EPISODES_OMNI_MATH:-100}"
EVAL_EPISODES_OMNI_MATH="${EVAL_EPISODES_OMNI_MATH:-20}"
OMNI_VALIDATION_EPISODES="${OMNI_VALIDATION_EPISODES:-10}"
OMNI_TEST_EPISODES="${OMNI_TEST_EPISODES:-40}"

TRAIN_EPISODES_CLWEBBENCH="${TRAIN_EPISODES_CLWEBBENCH:-100}"
EVAL_EPISODES_CLWEBBENCH="${EVAL_EPISODES_CLWEBBENCH:-20}"
CLWEBBENCH_VALIDATION_EPISODES="${CLWEBBENCH_VALIDATION_EPISODES:-12}"
CLWEBBENCH_TEST_EPISODES="${CLWEBBENCH_TEST_EPISODES:-20}"

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

max_turns_for() {
    case "$1" in
        omni_math) echo "${MAX_TURNS_OMNI_MATH:-20}" ;;
        clwebbench) echo "${MAX_TURNS_CLWEBBENCH:-10}" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

train_episodes_for() {
    case "$1" in
        omni_math) echo "${TRAIN_EPISODES_OMNI_MATH}" ;;
        clwebbench) echo "${TRAIN_EPISODES_CLWEBBENCH}" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

eval_episodes_for() {
    case "$1" in
        omni_math) echo "${EVAL_EPISODES_OMNI_MATH}" ;;
        clwebbench) echo "${EVAL_EPISODES_CLWEBBENCH}" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

validation_episodes_for() {
    case "$1" in
        omni_math) echo "${OMNI_VALIDATION_EPISODES}" ;;
        clwebbench) echo "${CLWEBBENCH_VALIDATION_EPISODES}" ;;
        *) echo "0" ;;
    esac
}

test_episodes_for() {
    case "$1" in
        omni_math) echo "${OMNI_TEST_EPISODES}" ;;
        clwebbench) echo "${CLWEBBENCH_TEST_EPISODES}" ;;
        *) echo "0" ;;
    esac
}

launch_one() {
    local benchmark="$1"
    local reward_mode="$2"
    local model="$3"
    local max_turns train_episodes eval_episodes validation_episodes test_episodes model_tag run_name log_dir log_path
    local -a cmd

    max_turns="$(max_turns_for "$benchmark")"
    train_episodes="$(train_episodes_for "$benchmark")"
    eval_episodes="$(eval_episodes_for "$benchmark")"
    validation_episodes="$(validation_episodes_for "$benchmark")"
    test_episodes="$(test_episodes_for "$benchmark")"
    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    if [[ "$benchmark" == "clwebbench" ]]; then
        run_name="${benchmark}_${reward_mode}_gepa_${model_tag}_${RUN_STAMP}"
        log_dir="baseline_logs/gepa_${benchmark}_${reward_mode}_${RUN_STAMP}"
    else
        run_name="${benchmark}_gepa_${model_tag}_${RUN_STAMP}"
        log_dir="baseline_logs/gepa_${benchmark}_${RUN_STAMP}"
    fi
    mkdir -p "$log_dir"
    log_path="${log_dir}/${run_name}.log"

    echo "Launching GEPA for ${model}"
    echo "  benchmark: ${benchmark}"
    if [[ "$benchmark" == "clwebbench" ]]; then
        echo "  reward   : ${reward_mode}"
    fi
    echo "  run_name : ${run_name}"
    echo "  log      : ${log_path}"

    cmd=(
        python gepa_repro/run_gepa_benchmark.py
        --benchmark "$benchmark"
        --reflection-lm "openrouter-direct:${model}"
        --train-episodes "$train_episodes"
        --eval-episodes "$eval_episodes"
        --validation-episodes "$validation_episodes"
        --test-episodes "$test_episodes"
        --max-metric-calls "$MAX_METRIC_CALLS"
        --reflection-minibatch-size "$REFLECTION_MINIBATCH_SIZE"
        --max-workers "$MAX_WORKERS"
        --max-turns "$max_turns"
        --run-name "$run_name"
        --seed "$SEED"
    )
    if [[ "$benchmark" == "omni_math" ]]; then
        cmd+=(--omni-validation-episodes "$OMNI_VALIDATION_EPISODES")
    fi
    if [[ "$benchmark" == "clwebbench" ]]; then
        cmd+=(--clwebbench-env "$CLWEBBENCH_ENV")
    fi

    (
        MODEL_ID="$model" \
        GEPA_OPENROUTER_MODEL="$model" \
        CLWEBBENCH_REWARD_MODE="$reward_mode" \
        "${cmd[@]}"
    ) >"$log_path" 2>&1 &

    PIDS+=("$!")
    RUN_NAMES+=("$run_name")
    LOG_PATHS+=("$log_path")
}

run_benchmark() {
    local benchmark="$1"
    local reward_mode="${2:-binary}"
    local train_episodes eval_episodes validation_episodes test_episodes

    train_episodes="$(train_episodes_for "$benchmark")"
    eval_episodes="$(eval_episodes_for "$benchmark")"
    validation_episodes="$(validation_episodes_for "$benchmark")"
    test_episodes="$(test_episodes_for "$benchmark")"

    echo "══════════════════════════════════════════════════════════"
    echo "  Baseline            : GEPA"
    echo "  Benchmark           : ${benchmark}"
    if [[ "$benchmark" == "clwebbench" ]]; then
        echo "  Env                 : ${CLWEBBENCH_ENV}"
        echo "  Eval mode           : direct JSON eval"
        echo "  Reward mode         : ${reward_mode}"
    fi
    echo "  Models              : ${MODELS[*]}"
    echo "  Train episodes      : ${train_episodes}"
    if [[ "$test_episodes" -gt 0 ]]; then
        echo "  Validation/Test     : ${validation_episodes}/${test_episodes}"
    else
        echo "  Eval episodes       : ${eval_episodes}"
    fi
    echo "  Max metric calls    : ${MAX_METRIC_CALLS}"
    echo "  Reflection batch    : ${REFLECTION_MINIBATCH_SIZE}"
    echo "  Max workers         : ${MAX_WORKERS}"
    echo "  Max turns           : $(max_turns_for "$benchmark")"
    echo "  Reflection tokens   : ${GEPA_OPENROUTER_MAX_TOKENS}"
    echo "══════════════════════════════════════════════════════════"
    echo ""

    PIDS=()
    RUN_NAMES=()
    LOG_PATHS=()

    for model in "${MODELS[@]}"; do
        launch_one "$benchmark" "$reward_mode" "$model"
    done

    local status=0
    for i in "${!PIDS[@]}"; do
        if wait "${PIDS[$i]}"; then
            echo "[OK]   ${RUN_NAMES[$i]}"
        else
            echo "[FAIL] ${RUN_NAMES[$i]}  log=${LOG_PATHS[$i]}"
            status=1
        fi
    done

    echo ""
    return "$status"
}

overall_status=0
for benchmark in $BENCHMARKS; do
    if [[ "$benchmark" == "clwebbench" ]]; then
        for reward_mode in $CLWEBBENCH_REWARD_MODES; do
            if ! run_benchmark "$benchmark" "$reward_mode"; then
                overall_status=1
            fi
        done
    else
        if ! run_benchmark "$benchmark"; then
            overall_status=1
        fi
    fi
done

echo "Finished."
exit "$overall_status"
