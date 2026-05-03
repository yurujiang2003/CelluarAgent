#!/usr/bin/env bash
# run_evoprompt.sh — Run EvoPrompt on Omni-MATH and CLWebBench with project-aligned defaults.
# For CLWebBench, this launcher uses the direct JSON eval path: the model reads
# one task observation and submits the final JSON state/action directly.
#
# Usage:
#   bash evoprompt_repro/run_evoprompt.sh
#   BENCHMARKS="omni_math clwebbench" bash evoprompt_repro/run_evoprompt.sh
#   BENCHMARKS="clwebbench" CLWEBBENCH_ENV=corpdesk bash evoprompt_repro/run_evoprompt.sh
#   BENCHMARKS="clwebbench" VAL_WORKERS=8 EVAL_WORKERS=8 bash evoprompt_repro/run_evoprompt.sh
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
export OPENROUTER_X_TITLE="${OPENROUTER_X_TITLE:-CelluarAgent EvoPrompt}"
export LLM_STREAM="${LLM_STREAM:-1}"
export EVOPROMPT_PARAPHRASE_OPENROUTER_TEMPERATURE="${EVOPROMPT_PARAPHRASE_OPENROUTER_TEMPERATURE:-}"
export EVOPROMPT_PARAPHRASE_OPENROUTER_MAX_TOKENS="${EVOPROMPT_PARAPHRASE_OPENROUTER_MAX_TOKENS:-2000}"
export EVOPROMPT_EVOLVE_OPENROUTER_TEMPERATURE="${EVOPROMPT_EVOLVE_OPENROUTER_TEMPERATURE:-}"
export EVOPROMPT_EVOLVE_OPENROUTER_MAX_TOKENS="${EVOPROMPT_EVOLVE_OPENROUTER_MAX_TOKENS:-2000}"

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

POP_SIZE="${POP_SIZE:-10}"
NUM_GENERATIONS="${NUM_GENERATIONS:-10}"
FITNESS_K="${FITNESS_K:-10}"
SEED="${SEED:-42}"
VAL_WORKERS="${VAL_WORKERS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"

VAL_EPISODES_OMNI_MATH="${VAL_EPISODES_OMNI_MATH:-10}"
TEST_EPISODES_OMNI_MATH="${TEST_EPISODES_OMNI_MATH:-40}"

VAL_EPISODES_CLWEBBENCH="${VAL_EPISODES_CLWEBBENCH:-12}"
TEST_EPISODES_CLWEBBENCH="${TEST_EPISODES_CLWEBBENCH:-20}"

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

val_episodes_for() {
    case "$1" in
        omni_math) echo "${VAL_EPISODES_OMNI_MATH}" ;;
        clwebbench) echo "${VAL_EPISODES_CLWEBBENCH}" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

test_episodes_for() {
    case "$1" in
        omni_math) echo "${TEST_EPISODES_OMNI_MATH}" ;;
        clwebbench) echo "${TEST_EPISODES_CLWEBBENCH}" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

launch_one() {
    local benchmark="$1"
    local reward_mode="$2"
    local model="$3"
    local max_turns val_episodes test_episodes model_tag run_name log_dir log_path
    local -a cmd

    max_turns="$(max_turns_for "$benchmark")"
    val_episodes="$(val_episodes_for "$benchmark")"
    test_episodes="$(test_episodes_for "$benchmark")"
    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    if [[ "$benchmark" == "clwebbench" ]]; then
        run_name="${benchmark}_${reward_mode}_evoprompt_${model_tag}_${RUN_STAMP}"
        log_dir="baseline_logs/evoprompt_${benchmark}_${reward_mode}_${RUN_STAMP}"
    else
        run_name="${benchmark}_evoprompt_${model_tag}_${RUN_STAMP}"
        log_dir="baseline_logs/evoprompt_${benchmark}_${RUN_STAMP}"
    fi
    mkdir -p "$log_dir"
    log_path="${log_dir}/${run_name}.log"

    echo "Launching EvoPrompt for ${model}"
    echo "  benchmark: ${benchmark}"
    if [[ "$benchmark" == "clwebbench" ]]; then
        echo "  reward   : ${reward_mode}"
    fi
    echo "  run_name : ${run_name}"
    echo "  log      : ${log_path}"

    cmd=(
        python evoprompt_repro/run_evoprompt_benchmark.py
        --benchmark "$benchmark"
        --paraphrase-engine "openrouter-direct:${model}"
        --evolve-engine "openrouter-direct:${model}"
        --pop-size "$POP_SIZE"
        --num-generations "$NUM_GENERATIONS"
        --fitness-k "$FITNESS_K"
        --val-episodes "$val_episodes"
        --val-workers "$VAL_WORKERS"
        --eval-episodes "$test_episodes"
        --eval-workers "$EVAL_WORKERS"
        --eval-pool test
        --max-turns "$max_turns"
        --run-name "$run_name"
        --seed "$SEED"
    )
    if [[ "$benchmark" == "clwebbench" ]]; then
        cmd+=(--clwebbench-env "$CLWEBBENCH_ENV")
    fi

    (
        MODEL_ID="$model" \
        EVOPROMPT_PARAPHRASE_OPENROUTER_MODEL="$model" \
        EVOPROMPT_EVOLVE_OPENROUTER_MODEL="$model" \
        CLWEBBENCH_REWARD_MODE="$reward_mode" \
        "${cmd[@]}"
    ) >"$log_path" 2>&1 &

    PIDS+=("$!")
    RUN_NAMES+=("$run_name")
    LOG_PATHS+=("$log_path")
}

print_benchmark_plan() {
    local benchmark="$1"
    local reward_mode="${2:-binary}"
    local val_episodes test_episodes

    val_episodes="$(val_episodes_for "$benchmark")"
    test_episodes="$(test_episodes_for "$benchmark")"

    echo "══════════════════════════════════════════════════════════"
    echo "  Baseline            : EvoPrompt"
    echo "  Benchmark           : ${benchmark}"
    if [[ "$benchmark" == "clwebbench" ]]; then
        echo "  Env                 : ${CLWEBBENCH_ENV}"
        echo "  Eval mode           : direct JSON eval"
        echo "  Reward mode         : ${reward_mode}"
    fi
    echo "  Models              : ${MODELS[*]}"
    echo "  Fitness K           : ${FITNESS_K}"
    echo "  Validation/Test     : ${val_episodes}/${test_episodes}"
    echo "  Val/Eval workers    : ${VAL_WORKERS}/${EVAL_WORKERS}"
    echo "  Pop size / Gens     : ${POP_SIZE}/${NUM_GENERATIONS}"
    echo "  Max turns           : $(max_turns_for "$benchmark")"
    echo "══════════════════════════════════════════════════════════"
    echo ""
}

PIDS=()
RUN_NAMES=()
LOG_PATHS=()

overall_status=0
for benchmark in $BENCHMARKS; do
    if [[ "$benchmark" == "clwebbench" ]]; then
        for reward_mode in $CLWEBBENCH_REWARD_MODES; do
            print_benchmark_plan "$benchmark" "$reward_mode"
            for model in "${MODELS[@]}"; do
                [[ -z "${model}" ]] && continue
                launch_one "$benchmark" "$reward_mode" "$model"
            done
        done
    else
        print_benchmark_plan "$benchmark"
        for model in "${MODELS[@]}"; do
            [[ -z "${model}" ]] && continue
            launch_one "$benchmark" "binary" "$model"
        done
    fi
done

for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[OK]   ${RUN_NAMES[$i]}"
    else
        echo "[FAIL] ${RUN_NAMES[$i]}  log=${LOG_PATHS[$i]}"
        overall_status=1
    fi
done

echo "Finished."
exit "$overall_status"
