#!/usr/bin/env bash
# run_textgrad_parallel.sh — Run TextGrad experiments serially using the
# same benchmark materials/splits as the main project scripts.
#
# Usage:
#   bash example/run_textgrad_parallel.sh
#   BENCHMARK=terminal_bench bash example/run_textgrad_parallel.sh
#   BENCHMARK=swebench TRAIN_EPISODES=4 EVAL_EPISODES=2 bash example/run_textgrad_parallel.sh
#   BENCHMARK=clwebbench CLWEBBENCH_ENV=corpdesk bash example/run_textgrad_parallel.sh
#   TRAIN_EPISODES=100 BATCH_SIZE=5 EVAL_EVERY=1 bash example/run_textgrad_parallel.sh
#   TRAIN_EPISODES=100 BATCH_SIZE=5 EVAL_EVERY=1 EVAL_MAX_WORKERS=32 bash example/run_textgrad_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BENCHMARK="${BENCHMARK:-omni_math}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-baseline_logs/textgrad_${BENCHMARK}_${RUN_STAMP}}"
mkdir -p "$LOG_DIR"

case "$BENCHMARK" in
    omni_math)
        DEFAULT_MAX_TURNS=20
        ;;
    terminal_bench)
        DEFAULT_MAX_TURNS=60
        ;;
    swebench)
        DEFAULT_MAX_TURNS=200
        ;;
    clwebbench)
        DEFAULT_MAX_TURNS=10
        ;;
    *)
        echo "Unsupported BENCHMARK=$BENCHMARK"
        exit 1
        ;;
esac

TRAIN_EPISODES="${TRAIN_EPISODES:-8}"
EVAL_EPISODES="${EVAL_EPISODES:-4}"
BATCH_SIZE="${BATCH_SIZE:-2}"
if [[ "$BATCH_SIZE" -le 0 ]]; then
    echo "BATCH_SIZE must be a positive integer"
    exit 1
fi
DEFAULT_MAX_STEPS="$(((TRAIN_EPISODES + BATCH_SIZE - 1) / BATCH_SIZE))"
MAX_STEPS="${MAX_STEPS:-$DEFAULT_MAX_STEPS}"
EVAL_EVERY="${EVAL_EVERY:-1}"
EVAL_MAX_WORKERS="${EVAL_MAX_WORKERS:-1}"
MAX_TURNS="${MAX_TURNS:-$DEFAULT_MAX_TURNS}"
GRADIENT_MEMORY="${GRADIENT_MEMORY:-2}"
SEED="${SEED:-42}"
CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-corpdesk}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export LLM_STREAM="${LLM_STREAM:-1}"
export TEXTGRAD_OPENROUTER_TEMPERATURE="${TEXTGRAD_OPENROUTER_TEMPERATURE:-}"
export TEXTGRAD_OPENROUTER_MAX_TOKENS="${TEXTGRAD_OPENROUTER_MAX_TOKENS:-2000}"

# Keep the benchmark materials aligned with the project scripts.
export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" && -d "environment/tasks/omni_math/dataset" ]]; then
    export OMNI_MATH_LOCAL_DATASET="environment/tasks/omni_math/dataset"
fi

export TB_SUBSET="${TB_SUBSET:-core-v0.1.1}"
export TB_TIMEOUT="${TB_TIMEOUT:-60}"
export TB_BUILD_TIMEOUT="${TB_BUILD_TIMEOUT:-600}"
if [[ -z "${TB_LOCAL_DATASET:-}" && -f "environment/tasks/terminal_bench/data/train_instances.jsonl" ]]; then
    export TB_LOCAL_DATASET="environment/tasks/terminal_bench/data"
fi
if [[ -z "${TB2_LOCAL_DATASET:-}" && -f "environment/tasks/terminal_bench_2/data/test_instances.jsonl" ]]; then
    export TB2_LOCAL_DATASET="environment/tasks/terminal_bench_2/data"
fi
export TB2_TIMEOUT="${TB2_TIMEOUT:-60}"
export TB2_BUILD_TIMEOUT="${TB2_BUILD_TIMEOUT:-600}"

export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"
export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-test}"
if [[ -z "${SWEBENCH_LOCAL_DATASET:-}" && -f "environment/tasks/swebench/data/train_instances.jsonl" ]]; then
    export SWEBENCH_LOCAL_DATASET="environment/tasks/swebench/data"
fi
if [[ -n "${SWEBENCH_LOCAL_DATASET:-}" ]]; then
    export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-1}"
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
fi

export CLWEBBENCH_ROOT="${CLWEBBENCH_ROOT:-environment/tasks/clwebbench/CLWebBench}"
export CLWEBBENCH_REWARD_MODE="${CLWEBBENCH_REWARD_MODE:-binary}"

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

run_one() {
    local model="$1"
    local model_tag
    local run_name
    local log_path
    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    run_name="${BENCHMARK}_textgrad_${model_tag}_${RUN_STAMP}"
    log_path="${LOG_DIR}/${run_name}.log"

    local -a cmd=(
        python textgrad_repro/run_textgrad_benchmark.py
        --benchmark "$BENCHMARK"
        --backward-engine "openrouter-direct:${model}"
        --train-episodes "$TRAIN_EPISODES"
        --eval-episodes "$EVAL_EPISODES"
        --batch-size "$BATCH_SIZE"
        --max-steps "$MAX_STEPS"
        --max-turns "$MAX_TURNS"
        --gradient-memory "$GRADIENT_MEMORY"
        --validation-revert
        --eval-every "$EVAL_EVERY"
        --eval-max-workers "$EVAL_MAX_WORKERS"
        --seed "$SEED"
        --run-name "$run_name"
    )

    if [[ "$BENCHMARK" == "clwebbench" ]]; then
        cmd+=(--clwebbench-env "$CLWEBBENCH_ENV")
    fi

    echo "Launching textgrad for ${model}"
    if [[ "$BENCHMARK" == "clwebbench" ]]; then
        echo "  reward   : primary=${CLWEBBENCH_REWARD_MODE}, also logs binary+fractional"
    fi
    echo "  run_name : ${run_name}"
    echo "  log      : ${log_path}"

    if (
        MODEL_ID="$model" \
        CLWEBBENCH_REWARD_MODE="${CLWEBBENCH_REWARD_MODE}" \
        "${cmd[@]}"
    ) >"$log_path" 2>&1; then
        echo "[OK]   ${run_name}"
        return 0
    fi

    echo "[FAIL] ${run_name}  log=${log_path}"
    return 1
}

echo "══════════════════════════════════════════════════════════"
echo "  Baseline        : textgrad"
echo "  Benchmark       : ${BENCHMARK}"
echo "  Models          : ${MODELS[*]}"
echo "  Train/Eval eps  : ${TRAIN_EPISODES}/${EVAL_EPISODES}"
echo "  Max steps       : ${MAX_STEPS}"
echo "  Batch size      : ${BATCH_SIZE}"
echo "  Eval every      : ${EVAL_EVERY} step(s)"
echo "  Eval workers    : ${EVAL_MAX_WORKERS}"
echo "  Max turns       : ${MAX_TURNS}"
echo "  API temperature : default"
echo "  Main loop toks  : 8000 (project default)"
echo "  Reflection toks : ${TEXTGRAD_OPENROUTER_MAX_TOKENS}"
echo "  Skill evolve    : 4000 (project default, project reference)"
echo "  Eval/action toks: 8000 (project default)"
echo "  Logs            : ${LOG_DIR}"
echo "  Materials       : aligned to project benchmark scripts"
if [[ "$BENCHMARK" == "terminal_bench" ]]; then
    echo "  TB protocol      : TB-1 train / TB-2 test"
fi
if [[ "$BENCHMARK" == "clwebbench" ]]; then
    echo "  CWB protocol     : legacy split (task ids 1-100 train, 101+ test)"
    echo "  Reward reporting : single rollout, logs both binary and fractional"
    echo "  Optimize target  : ${CLWEBBENCH_REWARD_MODE}"
fi
echo "══════════════════════════════════════════════════════════"
echo ""

status=0
for model in "${MODELS[@]}"; do
    if ! run_one "$model"; then
        status=1
    fi
    echo ""
done

echo "Finished. Logs are in ${LOG_DIR}"
exit "$status"
