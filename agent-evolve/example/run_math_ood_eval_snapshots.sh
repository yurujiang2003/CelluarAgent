#!/usr/bin/env bash
# run_math_ood_eval_snapshots.sh — Run OOD math inference for skill snapshots.
#
# Usage:
#   bash example/run_math_ood_eval_snapshots.sh ../omni_math_20260422_132834/skill_files
#   SNAPSHOT_GLOB='0005_after_cycle_005' EPISODES=20 bash example/run_math_ood_eval_snapshots.sh /abs/path/to/skill_files
#
# Local datasets only:
#   <BENCHMARK>_LOCAL_DATASET=/path/to/file.jsonl
#   OOD_DATASET_DIR=environment/tasks/omni_math/ood_dataset
#
# Local files may be json/jsonl/csv and should expose problem/question/prompt plus
# answer/target/final_answer, or a MATH-style solution with a boxed final answer.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
    echo "Usage: bash example/run_math_ood_eval_snapshots.sh /path/to/skill_files"
    exit 2
fi

SNAPSHOT_ROOT="$1"
if [[ "$SNAPSHOT_ROOT" != /* ]]; then
    SNAPSHOT_ROOT="$(cd "$OLDPWD" && cd "$(dirname "$SNAPSHOT_ROOT")" && pwd)/$(basename "$SNAPSHOT_ROOT")"
fi

if [[ ! -d "$SNAPSHOT_ROOT" ]]; then
    echo "ERROR: snapshot root not found: $SNAPSHOT_ROOT"
    exit 1
fi

EPISODES="${EPISODES:-256}"
PARALLEL_BATCH_SIZE="${PARALLEL_BATCH_SIZE:-${OMNI_MATH_PARALLEL_BATCH_SIZE:-1}}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
JUDGE_MODEL="${JUDGE_MODEL:-minimax/minimax-m2.7}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-2048}"
RETRY_MAX_TOKENS="${RETRY_MAX_TOKENS:-12000}"
EVAL_METHOD="${EVAL_METHOD:-local}"
SNAPSHOT_GLOB="${SNAPSHOT_GLOB:-*}"
SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-10}"
BENCHMARKS="${BENCHMARKS:-math aime olympiadbench numinamath svamp}"
BATCH_EXPERIMENT="${BATCH_EXPERIMENT:-math_ood_snapshot_eval_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-monitor/raw_logs/$BATCH_EXPERIMENT}"
SAVE_PROBLEMS="${SAVE_PROBLEMS:-}"
PRINT_OUTPUTS="${PRINT_OUTPUTS:-1}"
PRINT_OUTPUT_LIMIT="${PRINT_OUTPUT_LIMIT:-6000}"
OOD_DATASET_DIR="${OOD_DATASET_DIR:-environment/tasks/omni_math/ood_dataset}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"
export LLM_STREAM="${LLM_STREAM:-1}"
export OPENROUTER_REASONING_MAX_TOKENS="${OPENROUTER_REASONING_MAX_TOKENS:-256}"
export OPENROUTER_REASONING_EXCLUDE="${OPENROUTER_REASONING_EXCLUDE:-1}"
export OMNI_MATH_PARALLEL_BATCH_SIZE="$PARALLEL_BATCH_SIZE"

shopt -s nullglob
SNAPSHOTS=("$SNAPSHOT_ROOT"/$SNAPSHOT_GLOB)
shopt -u nullglob

DIR_SNAPSHOTS=()
for snapshot in "${SNAPSHOTS[@]}"; do
    [[ -d "$snapshot" ]] || continue
    if [[ -n "$SNAPSHOT_EVERY" ]]; then
        name="$(basename "$snapshot")"
        if [[ "$name" == "0000_initial" ]]; then
            DIR_SNAPSHOTS+=("$snapshot")
            continue
        fi
        if [[ "$name" =~ ^([0-9]+)_after_cycle_([0-9]+)$ ]]; then
            cycle_num="${BASH_REMATCH[2]}"
            cycle_num=$((10#$cycle_num))
            if (( cycle_num % SNAPSHOT_EVERY != 0 )); then
                continue
            fi
        fi
    fi
    DIR_SNAPSHOTS+=("$snapshot")
done

if [[ ${#DIR_SNAPSHOTS[@]} -eq 0 ]]; then
    echo "ERROR: no snapshot directories matched: $SNAPSHOT_ROOT/$SNAPSHOT_GLOB"
    [[ -n "$SNAPSHOT_EVERY" ]] && echo "       after SNAPSHOT_EVERY=$SNAPSHOT_EVERY filtering"
    exit 1
fi

benchmark_split() {
    case "$1" in
        gsm8k) echo "${GSM8K_SPLIT:-test}" ;;
        math) echo "${MATH_SPLIT:-test}" ;;
        aime) echo "${AIME_SPLIT:-train}" ;;
        olympiadbench) echo "${OLYMPIADBENCH_SPLIT:-train}" ;;
        numinamath) echo "${NUMINAMATH_SPLIT:-train}" ;;
        svamp) echo "${SVAMP_SPLIT:-test}" ;;
        *) echo "test" ;;
    esac
}

benchmark_local_dataset() {
    case "$1" in
        gsm8k)
            if [[ -n "${GSM8K_LOCAL_DATASET:-}" ]]; then
                echo "$GSM8K_LOCAL_DATASET"
            elif [[ -f "$OOD_DATASET_DIR/gsm8k_test.jsonl" ]]; then
                echo "$OOD_DATASET_DIR/gsm8k_test.jsonl"
            fi
            ;;
        math)
            if [[ -n "${MATH_LOCAL_DATASET:-}" ]]; then
                echo "$MATH_LOCAL_DATASET"
            elif [[ -f "$OOD_DATASET_DIR/math_test.jsonl" ]]; then
                echo "$OOD_DATASET_DIR/math_test.jsonl"
            fi
            ;;
        aime)
            if [[ -n "${AIME_LOCAL_DATASET:-}" ]]; then
                echo "$AIME_LOCAL_DATASET"
            elif [[ -f "$OOD_DATASET_DIR/aime_train.jsonl" ]]; then
                echo "$OOD_DATASET_DIR/aime_train.jsonl"
            fi
            ;;
        olympiadbench)
            if [[ -n "${OLYMPIADBENCH_LOCAL_DATASET:-}" ]]; then
                echo "$OLYMPIADBENCH_LOCAL_DATASET"
            elif [[ -f "$OOD_DATASET_DIR/olympiadbench_train.jsonl" ]]; then
                echo "$OOD_DATASET_DIR/olympiadbench_train.jsonl"
            fi
            ;;
        numinamath)
            if [[ -n "${NUMINAMATH_LOCAL_DATASET:-}" ]]; then
                echo "$NUMINAMATH_LOCAL_DATASET"
            elif [[ -f "$OOD_DATASET_DIR/numinamath_train.jsonl" ]]; then
                echo "$OOD_DATASET_DIR/numinamath_train.jsonl"
            fi
            ;;
        svamp)
            if [[ -n "${SVAMP_LOCAL_DATASET:-}" ]]; then
                echo "$SVAMP_LOCAL_DATASET"
            elif [[ -f "$OOD_DATASET_DIR/svamp_test.jsonl" ]]; then
                echo "$OOD_DATASET_DIR/svamp_test.jsonl"
            fi
            ;;
        *) echo "" ;;
    esac
}

echo "══════════════════════════════════════════════════════════"
echo "  Math OOD snapshot inference"
echo "  Snapshot root : $SNAPSHOT_ROOT"
echo "  Matched dirs  : ${#DIR_SNAPSHOTS[@]}"
[[ -n "$SNAPSHOT_EVERY" ]] && echo "  Snapshot every: $SNAPSHOT_EVERY"
echo "  Benchmarks    : $BENCHMARKS"
echo "  Batch exp     : $BATCH_EXPERIMENT"
echo "  Output root   : $OUTPUT_ROOT"
echo "  Episodes      : $EPISODES"
echo "  Parallel batch: $PARALLEL_BATCH_SIZE"
echo "  Max tokens    : $MAX_TOKENS"
echo "  Eval method   : $EVAL_METHOD"
echo "  OOD data dir  : $OOD_DATASET_DIR"
echo "  Judge model   : $JUDGE_MODEL"
echo "  LLM provider  : $LLM_PROVIDER"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID      : $MODEL_ID"
echo "══════════════════════════════════════════════════════════"
echo ""

for benchmark in $BENCHMARKS; do
    split="$(benchmark_split "$benchmark")"
    local_dataset="$(benchmark_local_dataset "$benchmark")"

    if [[ -z "$local_dataset" ]]; then
        echo "ERROR: missing local dataset for benchmark '$benchmark'"
        echo "       expected one of:"
        echo "         ${benchmark^^}_LOCAL_DATASET=/abs/path/to/file.jsonl"
        echo "         $OOD_DATASET_DIR/<benchmark-specific>.jsonl"
        exit 1
    fi

    for snapshot in "${DIR_SNAPSHOTS[@]}"; do
        name="$(basename "$snapshot")"
        output_dir="$OUTPUT_ROOT/$benchmark/$name"

        echo "──────────────────────────────────────────────────────────"
        echo "Benchmark          : $benchmark"
        echo "Snapshot           : $name"
        echo "Skills dir         : $snapshot"
        echo "Local dataset      : $local_dataset"
        echo "Split              : $split"
        echo "Output             : $output_dir"
        echo "──────────────────────────────────────────────────────────"

        SAVE_PROBLEMS_ARG=()
        if [[ -n "$SAVE_PROBLEMS" ]]; then
            SAVE_PROBLEMS_ARG=(--save-problems)
        fi
        PRINT_OUTPUTS_ARG=(--print-outputs)
        if [[ "$PRINT_OUTPUTS" == "0" || "$PRINT_OUTPUTS" == "false" || "$PRINT_OUTPUTS" == "False" ]]; then
            PRINT_OUTPUTS_ARG=(--no-print-outputs)
        fi
        LOCAL_DATASET_ARG=()
        if [[ -n "$local_dataset" ]]; then
            LOCAL_DATASET_ARG=(--local-dataset "$local_dataset")
        fi

        python environment/tasks/omni_math/scripts/eval_omni_math_infer.py \
            --task-name "$benchmark" \
            --skills-dir "$snapshot" \
            --output-dir "$output_dir" \
            --episodes "$EPISODES" \
            --parallel-batch-size "$PARALLEL_BATCH_SIZE" \
            --max-tokens "$MAX_TOKENS" \
            --retry-max-tokens "$RETRY_MAX_TOKENS" \
            --eval-method "$EVAL_METHOD" \
            --judge-model "$JUDGE_MODEL" \
            --judge-max-tokens "$JUDGE_MAX_TOKENS" \
            --split "$split" \
            --dataset "local/$benchmark" \
            --print-output-limit "$PRINT_OUTPUT_LIMIT" \
            "${LOCAL_DATASET_ARG[@]+"${LOCAL_DATASET_ARG[@]}"}" \
            "${PRINT_OUTPUTS_ARG[@]}" \
            "${SAVE_PROBLEMS_ARG[@]+"${SAVE_PROBLEMS_ARG[@]}"}"

        echo ""
    done
done

echo "Done. Results are under agent-evolve/$OUTPUT_ROOT"
