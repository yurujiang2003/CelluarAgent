#!/usr/bin/env bash
# run_omni_math_all_learned_ood_3models.sh — Run local-only Omni-MATH OOD eval
# for three model-specific learned-skill roots in parallel.
#
# Usage:
#   SKILL_FILES_ROOT_1=/abs/path/to/model1/skill_files \
#   SKILL_FILES_ROOT_2=/abs/path/to/model2/skill_files \
#   SKILL_FILES_ROOT_3=/abs/path/to/model3/skill_files \
#   bash example/run_omni_math_all_learned_ood_3models.sh
#
# Optional model labels (used only for naming/logging):
#   MODEL_1=qwen/qwen3-30b-a3b-instruct-2507
#   MODEL_2=deepseek/deepseek-v3.2
#   MODEL_3=z-ai/glm-5.1
#
# Common controls are forwarded to each child run:
#   BENCHMARKS, SNAPSHOT_GLOB, SNAPSHOT_EVERY, EPISODES,
#   PARALLEL_BATCH_SIZE, MAX_TOKENS, EVAL_METHOD,
#   OOD_DATASET_DIR, PRINT_OUTPUTS
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"

MODEL_1="${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
MODEL_2="${MODEL_2:-deepseek/deepseek-v3.2}"
MODEL_3="${MODEL_3:-z-ai/glm-5.1}"

SKILL_FILES_ROOT_1="${SKILL_FILES_ROOT_1:-}"
SKILL_FILES_ROOT_2="${SKILL_FILES_ROOT_2:-}"
SKILL_FILES_ROOT_3="${SKILL_FILES_ROOT_3:-}"

BENCHMARKS="${BENCHMARKS:-math aime olympiadbench numinamath svamp}"
EPISODES="${EPISODES:-50}"
PARALLEL_BATCH_SIZE="${PARALLEL_BATCH_SIZE:-32}"
MAX_TOKENS="${MAX_TOKENS:-1028}"
EVAL_METHOD="${EVAL_METHOD:-local}"
SNAPSHOT_GLOB="${SNAPSHOT_GLOB:-*}"
SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-10}"
OOD_DATASET_DIR="${OOD_DATASET_DIR:-environment/tasks/omni_math/ood_dataset}"
PRINT_OUTPUTS="${PRINT_OUTPUTS:-0}"

LOG_DIR="${LOG_DIR:-baseline_logs/omni_math_all_learned_ood_3models_${RUN_STAMP}}"
mkdir -p "$LOG_DIR"

resolve_abs_dir() {
    local path="$1"
    if [[ -z "$path" ]]; then
        echo ""
        return 0
    fi
    if [[ "$path" == /* ]]; then
        echo "$path"
        return 0
    fi
    echo "$(cd "$OLDPWD" && cd "$(dirname "$path")" && pwd)/$(basename "$path")"
}

sanitize_name() {
    printf '%s' "$1" | tr '/:' '__'
}

launch_one() {
    local slot="$1"
    local model="$2"
    local skill_root_raw="$3"
    local skill_root model_tag batch_experiment output_root log_path

    skill_root="$(resolve_abs_dir "$skill_root_raw")"
    if [[ -z "$skill_root" ]]; then
        echo "ERROR: SKILL_FILES_ROOT_${slot} is required."
        return 1
    fi
    if [[ ! -d "$skill_root" ]]; then
        echo "ERROR: skill_files root not found for slot ${slot}: $skill_root"
        return 1
    fi

    model_tag="$(sanitize_name "$model")"
    batch_experiment="omni_math_all_learned_ood_${model_tag}_${RUN_STAMP}"
    output_root="monitor/raw_logs/${batch_experiment}"
    log_path="${LOG_DIR}/${batch_experiment}.log"

    echo "Launching slot ${slot}"
    echo "  model            : ${model}"
    echo "  skill files root : ${skill_root}"
    echo "  batch experiment : ${batch_experiment}"
    echo "  output root      : ${output_root}"
    echo "  log              : ${log_path}"

    (
        export MODEL_ID="$model"
        export BENCHMARKS="$BENCHMARKS"
        export EPISODES="$EPISODES"
        export PARALLEL_BATCH_SIZE="$PARALLEL_BATCH_SIZE"
        export MAX_TOKENS="$MAX_TOKENS"
        export EVAL_METHOD="$EVAL_METHOD"
        export SNAPSHOT_GLOB="$SNAPSHOT_GLOB"
        export SNAPSHOT_EVERY="$SNAPSHOT_EVERY"
        export OOD_DATASET_DIR="$OOD_DATASET_DIR"
        export PRINT_OUTPUTS="$PRINT_OUTPUTS"
        export BATCH_EXPERIMENT="$batch_experiment"
        export OUTPUT_ROOT="$output_root"
        bash example/run_omni_math_all_learned_ood.sh "$skill_root"
    ) >"$log_path" 2>&1 &

    PIDS+=("$!")
    RUN_NAMES+=("$batch_experiment")
    LOG_PATHS+=("$log_path")
}

echo "══════════════════════════════════════════════════════════"
echo "  Omni-MATH learned-skill OOD sweep x3"
echo "  Models            : ${MODEL_1} | ${MODEL_2} | ${MODEL_3}"
echo "  Benchmarks        : ${BENCHMARKS}"
echo "  Episodes          : ${EPISODES}"
echo "  Parallel batch    : ${PARALLEL_BATCH_SIZE}"
echo "  Max tokens        : ${MAX_TOKENS}"
echo "  Snapshot glob     : ${SNAPSHOT_GLOB}"
echo "  Snapshot every    : ${SNAPSHOT_EVERY}"
echo "  OOD data dir      : ${OOD_DATASET_DIR}"
echo "  Eval method       : ${EVAL_METHOD}"
echo "  Log dir           : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

PIDS=()
RUN_NAMES=()
LOG_PATHS=()

launch_one 1 "$MODEL_1" "$SKILL_FILES_ROOT_1"
launch_one 2 "$MODEL_2" "$SKILL_FILES_ROOT_2"
launch_one 3 "$MODEL_3" "$SKILL_FILES_ROOT_3"

overall_status=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[OK]   ${RUN_NAMES[$i]}"
    else
        echo "[FAIL] ${RUN_NAMES[$i]}  log=${LOG_PATHS[$i]}"
        overall_status=1
    fi
done

echo ""
echo "Finished."
exit "$overall_status"
