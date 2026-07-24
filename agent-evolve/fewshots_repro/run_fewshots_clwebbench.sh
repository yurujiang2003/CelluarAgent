#!/usr/bin/env bash
# run_fewshots_clwebbench.sh — Run repeated CLWebBench few-shot selection runs.
#
# Usage:
#   bash fewshots_repro/run_fewshots_clwebbench.sh
#   REPEATS=20 CLWEBBENCH_ENV=corpdesk bash fewshots_repro/run_fewshots_clwebbench.sh
set -euo pipefail

cd "$(dirname "$0")/.."

BENCHMARK="clwebbench"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
REPEATS="${REPEATS:-20}"
VAL_EPISODES="${VAL_EPISODES:-10}"
TEST_EPISODES="${TEST_EPISODES:-22}"
MAX_TURNS="${MAX_TURNS:-10}"
BASE_SEED="${BASE_SEED:-42}"
LOG_DIR="${LOG_DIR:-baseline_logs/fewshots_${BENCHMARK}_${RUN_STAMP}}"

mkdir -p "$LOG_DIR"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export LLM_STREAM="${LLM_STREAM:-1}"

export CLWEBBENCH_ROOT="${CLWEBBENCH_ROOT:-$(pwd)/environment/tasks/clwebbench/CLWebBench}"
export CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-corpdesk}"
export CL_TRAIN_SIZE="${CL_TRAIN_SIZE:-50}"
export CL_EVAL_SIZE="${CL_EVAL_SIZE:-20}"
REWARD_MODES=(
    "${REWARD_MODE_1:-binary}"
    "${REWARD_MODE_2:-fractional}"
)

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
        local model_status=0
        export MODEL_ID="$model"

        for reward_mode in "${REWARD_MODES[@]}"; do
            local mode_dir score_table selected_table
            mode_dir="${model_log_dir}/${reward_mode}"
            score_table="${mode_dir}/val_scores.tsv"
            selected_table="${mode_dir}/selected_for_test.tsv"
            mkdir -p "$mode_dir"
            : >"$score_table"

            for ((i = 1; i <= REPEATS; i++)); do
                local seed run_name log_path results_path score
                seed=$((BASE_SEED + i - 1))
                run_name="${BENCHMARK}_${reward_mode}_fewshots_${model_tag}_${RUN_STAMP}_run$(printf '%02d' "$i")_val"
                log_path="${mode_dir}/${run_name}.log"
                results_path="fewshots_runs/${run_name}/results.json"

                echo "Launching ${model} ${reward_mode} val run ${i}/${REPEATS}"
                echo "  run_name : ${run_name}"
                echo "  seed     : ${seed}"
                echo "  env      : ${CLWEBBENCH_ENV}"
                echo "  reward   : ${reward_mode}"
                echo "  log      : ${log_path}"

                if CLWEBBENCH_REWARD_MODE="$reward_mode" python fewshots_repro/run_fewshots_benchmark.py \
                    --benchmark "$BENCHMARK" \
                    --pool val \
                    --clwebbench-env "$CLWEBBENCH_ENV" \
                    --cl-train-size "$CL_TRAIN_SIZE" \
                    --cl-eval-size "$CL_EVAL_SIZE" \
                    --eval-episodes "$VAL_EPISODES" \
                    --max-turns "$MAX_TURNS" \
                    --run-name "$run_name" \
                    --seed "$seed" \
                    >"$log_path" 2>&1; then
                    echo "[OK]   ${run_name}"
                    score="$(python - <<PY
import json
from pathlib import Path
path = Path(${results_path@Q})
data = json.loads(path.read_text(encoding="utf-8"))
print(data["summary"]["mean_score"])
PY
)"
                    printf '%s\t%s\t%s\t%s\n' "$score" "$seed" "$i" "$run_name" >>"$score_table"
                    echo "  val_score: ${score}"
                else
                    echo "[FAIL] ${run_name}  log=${log_path}"
                    model_status=1
                fi
                echo ""
            done

            if [[ ! -s "$score_table" ]]; then
                echo "[FAIL] model=${model} reward=${reward_mode}  no successful val runs"
                model_status=1
                continue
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

            echo "Best val score(s) for ${model} reward=${reward_mode}:"
            cat "$selected_table"
            echo ""

            while IFS=$'\t' read -r best_score seed run_idx val_run_name; do
                [[ -z "${seed:-}" ]] && continue
                local test_run_name test_log_path
                test_run_name="${BENCHMARK}_${reward_mode}_fewshots_${model_tag}_${RUN_STAMP}_run$(printf '%02d' "$run_idx")_test"
                test_log_path="${mode_dir}/${test_run_name}.log"

                echo "Launching ${model} ${reward_mode} test run from val winner"
                echo "  val_run   : ${val_run_name}"
                echo "  test_name : ${test_run_name}"
                echo "  seed      : ${seed}"
                echo "  val_score : ${best_score}"
                echo "  env       : ${CLWEBBENCH_ENV}"
                echo "  reward    : ${reward_mode}"
                echo "  log       : ${test_log_path}"

                if CLWEBBENCH_REWARD_MODE="$reward_mode" python fewshots_repro/run_fewshots_benchmark.py \
                    --benchmark "$BENCHMARK" \
                    --pool test \
                    --clwebbench-env "$CLWEBBENCH_ENV" \
                    --cl-train-size "$CL_TRAIN_SIZE" \
                    --cl-eval-size "$CL_EVAL_SIZE" \
                    --eval-episodes "$TEST_EPISODES" \
                    --max-turns "$MAX_TURNS" \
                    --run-name "$test_run_name" \
                    --seed "$seed" \
                    >"$test_log_path" 2>&1; then
                    echo "[OK]   ${test_run_name}"
                else
                    echo "[FAIL] ${test_run_name}  log=${test_log_path}"
                    model_status=1
                fi
                echo ""
            done <"$selected_table"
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
echo "  Reward modes  : ${REWARD_MODES[*]}"
echo "  Models        : ${MODELS[*]}"
echo "  Repeats       : ${REPEATS}"
echo "  Val episodes  : ${VAL_EPISODES}"
echo "  Test episodes : ${TEST_EPISODES}"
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
