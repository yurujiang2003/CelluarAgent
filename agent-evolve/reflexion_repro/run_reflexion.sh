#!/usr/bin/env bash
# run_reflexion.sh — Run Reflexion on Omni-MATH and CLWebBench with project-aligned defaults.
# For CLWebBench, this launcher uses the direct JSON eval path: the model reads
# one task observation and submits the final JSON state/action directly.
#
# Usage:
#   bash reflexion_repro/run_reflexion.sh
#   BENCHMARKS="omni_math clwebbench" bash reflexion_repro/run_reflexion.sh
#   BENCHMARKS="clwebbench" CLWEBBENCH_ENV=corpdesk bash reflexion_repro/run_reflexion.sh
#   REPEATS=20 BENCHMARKS="omni_math" bash reflexion_repro/run_reflexion.sh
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
export LLM_STREAM="${LLM_STREAM:-1}"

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

NUM_TRIALS="${NUM_TRIALS:-5}"
MEMORY_WINDOW="${MEMORY_WINDOW:-3}"
REFLECTION_MAX_TOKENS="${REFLECTION_MAX_TOKENS:-8000}"
REPEATS="${REPEATS:-20}"
BASE_SEED="${BASE_SEED:-42}"

OMNI_TEST_EPISODES="${OMNI_TEST_EPISODES:-40}"

CLWEBBENCH_TEST_EPISODES="${CLWEBBENCH_TEST_EPISODES:-20}"

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

sanitize_name() {
    printf '%s' "$1" | tr -c '[:alnum:]_-' '_'
}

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

test_episodes_for() {
    case "$1" in
        omni_math) echo "${OMNI_TEST_EPISODES}" ;;
        clwebbench) echo "${CLWEBBENCH_TEST_EPISODES}" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}
launch_model() {
    local benchmark="$1"
    local reward_mode="$2"
    local model="$3"
    local max_turns test_episodes model_tag model_log_dir
    local -a cmd
    max_turns="$(max_turns_for "$benchmark")"
    test_episodes="$(test_episodes_for "$benchmark")"
    model_tag="$(printf '%s' "$model" | tr '/:' '__')"
    if [[ "$benchmark" == "clwebbench" ]]; then
        model_log_dir="baseline_logs/reflexion_${benchmark}_${reward_mode}_${RUN_STAMP}/${model_tag}"
    else
        model_log_dir="baseline_logs/reflexion_${benchmark}_${RUN_STAMP}/${model_tag}"
    fi
    mkdir -p "$model_log_dir"

    (
        local model_status=0
        export MODEL_ID="$model"
        local score_table selected_table
        score_table="${model_log_dir}/test_scores.tsv"
        selected_table="${model_log_dir}/selected_best.tsv"
        : >"$score_table"

        for ((i = 1; i <= REPEATS; i++)); do
            local seed run_name log_path results_path score
            seed=$((BASE_SEED + i - 1))
            if [[ "$benchmark" == "clwebbench" ]]; then
                run_name="${benchmark}_${reward_mode}_reflexion_${model_tag}_${RUN_STAMP}_run$(printf '%02d' "$i")_test"
            else
                run_name="${benchmark}_reflexion_${model_tag}_${RUN_STAMP}_run$(printf '%02d' "$i")_test"
            fi
            log_path="${model_log_dir}/${run_name}.log"
            results_path="reflexion_runs/$(sanitize_name "$run_name")/results.json"

            echo "Launching ${model} test-time reflexion run ${i}/${REPEATS}"
            echo "  benchmark: ${benchmark}"
            if [[ "$benchmark" == "clwebbench" ]]; then
                echo "  reward   : ${reward_mode}"
                echo "  env      : ${CLWEBBENCH_ENV}"
            fi
            echo "  run_name : ${run_name}"
            echo "  seed     : ${seed}"
            echo "  log      : ${log_path}"

            cmd=(
                python reflexion_repro/run_reflexion_benchmark.py
                --benchmark "$benchmark"
                --pool test
                --eval-episodes "$test_episodes"
                --num-trials "$NUM_TRIALS"
                --memory-window "$MEMORY_WINDOW"
                --reflection-max-tokens "$REFLECTION_MAX_TOKENS"
                --max-turns "$max_turns"
                --run-name "$run_name"
                --seed "$seed"
            )
            if [[ "$benchmark" == "clwebbench" ]]; then
                cmd+=(--clwebbench-env "$CLWEBBENCH_ENV")
            fi

            if CLWEBBENCH_REWARD_MODE="$reward_mode" "${cmd[@]}" >"$log_path" 2>&1; then
                echo "[OK]   ${run_name}"
                score="$(python - <<PY
import json
from pathlib import Path
path = Path(${results_path@Q})
data = json.loads(path.read_text(encoding="utf-8"))
print(data["summary"]["mean_best_score"])
PY
)"
                printf '%s\t%s\t%s\t%s\n' "$score" "$seed" "$i" "$run_name" >>"$score_table"
                echo "  test_score: ${score}"
            else
                echo "[FAIL] ${run_name}  log=${log_path}"
                model_status=1
            fi
            echo ""
        done

        if [[ ! -s "$score_table" ]]; then
            echo "[FAIL] model=${model}  no successful test runs"
            exit 1
        fi

        python - <<PY >"$selected_table"
from pathlib import Path

rows = []
for line in Path(${score_table@Q}).read_text(encoding="utf-8").splitlines():
    score, seed, run_idx, run_name = line.split("\t")
    rows.append((float(score), seed, run_idx, run_name))

best = max(score for score, *_ in rows)
for score, seed, run_idx, run_name in rows:
    if score == best:
        print(f"{score}\t{seed}\t{run_idx}\t{run_name}")
PY

        echo "Best test score(s) for ${model}:"
        cat "$selected_table"
        echo ""
        exit "$model_status"
    ) &

    PIDS+=("$!")
    MODEL_NAMES+=("$model")
    MODEL_LOG_DIRS+=("$model_log_dir")
}

run_benchmark() {
    local benchmark="$1"
    local reward_mode="${2:-binary}"
    local test_episodes
    test_episodes="$(test_episodes_for "$benchmark")"

    echo "══════════════════════════════════════════════════════════"
    echo "  Baseline            : Reflexion"
    echo "  Mode                : test-time reflection + best-of-${REPEATS}"
    echo "  Benchmark           : ${benchmark}"
    if [[ "$benchmark" == "clwebbench" ]]; then
        echo "  Env                 : ${CLWEBBENCH_ENV}"
        echo "  Eval mode           : direct JSON eval"
        echo "  Reward mode         : ${reward_mode}"
    fi
    echo "  Models              : ${MODELS[*]}"
    echo "  Test episodes       : ${test_episodes}"
    echo "  Repeats             : ${REPEATS}"
    echo "  Trials per task     : ${NUM_TRIALS}"
    echo "  Memory window       : ${MEMORY_WINDOW}"
    echo "  Max turns           : $(max_turns_for "$benchmark")"
    echo "  Reflection tokens   : ${REFLECTION_MAX_TOKENS}"
    echo "══════════════════════════════════════════════════════════"
    echo ""

    PIDS=()
    MODEL_NAMES=()
    MODEL_LOG_DIRS=()

    for model in "${MODELS[@]}"; do
        [[ -z "${model}" ]] && continue
        launch_model "$benchmark" "$reward_mode" "$model"
    done

    local status=0
    for i in "${!PIDS[@]}"; do
        if wait "${PIDS[$i]}"; then
            echo "[OK]   model=${MODEL_NAMES[$i]}"
        else
            echo "[FAIL] model=${MODEL_NAMES[$i]}  logs=${MODEL_LOG_DIRS[$i]}"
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
