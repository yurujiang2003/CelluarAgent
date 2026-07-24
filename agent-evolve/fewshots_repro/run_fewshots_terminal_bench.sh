#!/usr/bin/env bash
# run_fewshots_terminal_bench.sh — Run the static-fewshots baseline on the
# Terminal-Bench held-out test pool. Few-shot examples are constructed from
# TB-1 train tasks (in `fewshots_repro/fewshots/terminal_bench.md`) and
# evaluated on the TB-2 88-task test pool — the cross-distribution OOD
# protocol used by this project.
#
# The fewshots prompt is static across episodes and seeds, so the
# "REPEATS × val → pick best → test" pattern used by other baselines (e.g.
# `run_fewshots_omni_math.sh`) is redundant here: each repeat differs only
# in task ordering. Default REPEATS=1; override only if you want a noise
# band across multiple shuffles.
#
# Usage:
#   bash fewshots_repro/run_fewshots_terminal_bench.sh
#   REPEATS=3 MAX_TURNS=80 bash fewshots_repro/run_fewshots_terminal_bench.sh
#   MODEL_1=z-ai/glm-5.1 MODEL_2= MODEL_3= bash ...   # single-model run
#
# Post-hoc val/test split is done separately by reading the produced
# `fewshots_runs/<run_name>/results.json` and splitting episodes by
# task_id with the project's standard seed (12345, 20/80).

set -euo pipefail

cd "$(dirname "$0")/.."

BENCHMARK="terminal_bench"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
REPEATS="${REPEATS:-1}"
MAX_TURNS="${MAX_TURNS:-50}"
BASE_SEED="${BASE_SEED:-42}"
SPLIT_SEED="${SPLIT_SEED:-12345}"
SPLIT_VAL_FRAC="${SPLIT_VAL_FRAC:-0.2}"
POOL="${POOL:-test}"
LOG_DIR="${LOG_DIR:-baseline_logs/fewshots_${BENCHMARK}_${RUN_STAMP}}"

mkdir -p "$LOG_DIR"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export LLM_STREAM="${LLM_STREAM:-1}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is required."
    exit 1
fi

# ─── TB-2 dataset + held-out test split (val=18, test=70 by default) ─────
TB2_FULL_JSONL="environment/tasks/terminal_bench_2/data/test_instances.jsonl"
if [[ ! -f "$TB2_FULL_JSONL" ]]; then
    echo "ERROR: TB-2 dataset not found at $TB2_FULL_JSONL"
    echo "Run: python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py"
    exit 1
fi

EVAL_SPLIT_DIR="${EVAL_SPLIT_DIR:-environment/tasks/terminal_bench_2/data/eval_split}"
if [[ ! -f "$EVAL_SPLIT_DIR/test_instances.jsonl" ]]; then
    echo "Generating held-out eval split (seed=${SPLIT_SEED}, val_frac=${SPLIT_VAL_FRAC}) ..."
    python environment/tasks/terminal_bench_2/scripts/split_tb2_dataset.py \
        --source "$TB2_FULL_JSONL" \
        --out-dir "$EVAL_SPLIT_DIR" \
        --seed "$SPLIT_SEED" \
        --val-frac "$SPLIT_VAL_FRAC"
fi

# Episodes default to the test-split size — adapter routes pool=test through
# next_sample() which iterates the loaded JSONL in order; we point it at the
# 70-task held-out file via TB2_LOCAL_DATASET below.
EVAL_TEST_COUNT=$(wc -l < "$EVAL_SPLIT_DIR/test_instances.jsonl" | tr -d ' ')
EVAL_EPISODES="${EVAL_EPISODES:-$EVAL_TEST_COUNT}"

export TB2_LOCAL_DATASET="$EVAL_SPLIT_DIR"
export TB2_SPLIT=test

FEWSHOTS_FILE="fewshots_repro/fewshots/terminal_bench.md"
if grep -q "__FILL_ME_IN__" "$FEWSHOTS_FILE" 2>/dev/null; then
    echo "ERROR: $FEWSHOTS_FILE still contains __FILL_ME_IN__ sentinel."
    echo "Fill in real worked examples before running."
    exit 1
fi

MODELS=()
for var in MODEL_1 MODEL_2 MODEL_3; do
    val="${!var:-}"
    [[ -n "$val" ]] && MODELS+=("$val")
done
if [[ ${#MODELS[@]} -eq 0 ]]; then
    MODELS=(
        "qwen/qwen3-30b-a3b-instruct-2507"
        "deepseek/deepseek-v3.2"
        "z-ai/glm-5.1"
    )
fi

PIDS=()
MODEL_NAMES=()
MODEL_LOG_DIRS=()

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
            local seed run_name log_path results_path score
            seed=$((BASE_SEED + i - 1))
            run_name="${BENCHMARK}_fewshots_${model_tag}_${RUN_STAMP}_run$(printf '%02d' "$i")"
            log_path="${model_log_dir}/${run_name}.log"
            results_path="fewshots_runs/${run_name}/results.json"

            echo "Launching ${model} run ${i}/${REPEATS}"
            echo "  run_name : ${run_name}"
            echo "  pool     : ${POOL}"
            echo "  episodes : ${EVAL_EPISODES}"
            echo "  seed     : ${seed}"
            echo "  log      : ${log_path}"

            if python fewshots_repro/run_fewshots_benchmark.py \
                --benchmark "$BENCHMARK" \
                --pool "$POOL" \
                --eval-episodes "$EVAL_EPISODES" \
                --max-turns "$MAX_TURNS" \
                --run-name "$run_name" \
                --seed "$seed" \
                >"$log_path" 2>&1; then
                echo "[OK]   ${run_name}"
                if [[ -f "$results_path" ]]; then
                    score="$(python - <<PY
import json
from pathlib import Path
data = json.loads(Path(${results_path@Q}).read_text(encoding='utf-8'))
print(data['summary'].get('mean_score', ''))
PY
)"
                    echo "  mean_score: ${score}"
                fi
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
echo "  Baseline      : fewshots (static)"
echo "  Benchmark     : ${BENCHMARK}"
echo "  Demos source  : ${FEWSHOTS_FILE} (TB-1 train tasks)"
echo "  Eval split    : ${EVAL_SPLIT_DIR}/test_instances.jsonl"
echo "  Eval pool     : ${POOL} (${EVAL_EPISODES} episodes, seed=${SPLIT_SEED}, val_frac=${SPLIT_VAL_FRAC})"
echo "  Models        : ${MODELS[*]}"
echo "  Repeats       : ${REPEATS}"
echo "  Max turns     : ${MAX_TURNS}"
echo "  Base seed     : ${BASE_SEED}"
echo "  Logs          : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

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

echo ""
echo "Finished. Per-run results: fewshots_runs/${BENCHMARK}_fewshots_*_${RUN_STAMP}_run*/results.json"
echo "Aggregate launcher logs: ${LOG_DIR}"
exit "$status"
