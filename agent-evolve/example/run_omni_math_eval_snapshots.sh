#!/usr/bin/env bash
# run_omni_math_eval_snapshots.sh — Run inference for every Omni-MATH skill snapshot.
#
# Usage:
#   bash example/run_omni_math_eval_snapshots.sh ../omni_math_20260422_132834/skill_files
#   EPISODES=50 MAX_TOKENS=8192 PARALLEL_BATCH_SIZE=8 bash example/run_omni_math_eval_snapshots.sh /abs/path/to/skill_files
#   SNAPSHOT_GLOB='00*_after_cycle_*' bash example/run_omni_math_eval_snapshots.sh ../run/skill_files
#
# Each subdirectory under skill_files is loaded as preloaded learned-skill
# context and run by direct inference. This bypasses env_* tools entirely:
# no env_step, no reflection, no evolution, no skill writes. Evaluation can
# be applied to the generated JSONL files later.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
    echo "Usage: bash example/run_omni_math_eval_snapshots.sh /path/to/skill_files"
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

EPISODES="${EPISODES:-50}"
PARALLEL_BATCH_SIZE="${PARALLEL_BATCH_SIZE:-${OMNI_MATH_PARALLEL_BATCH_SIZE:-1}}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
JUDGE_MODEL="${JUDGE_MODEL:-minimax/minimax-m2.7}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-2048}"
RETRY_MAX_TOKENS="${RETRY_MAX_TOKENS:-12000}"
EVAL_METHOD="${EVAL_METHOD:-rule}"
SNAPSHOT_GLOB="${SNAPSHOT_GLOB:-*}"
BATCH_EXPERIMENT="${BATCH_EXPERIMENT:-omni_math_snapshot_eval_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-monitor/raw_logs/$BATCH_EXPERIMENT}"
SAVE_PROBLEMS="${SAVE_PROBLEMS:-}"
PRINT_OUTPUTS="${PRINT_OUTPUTS:-1}"
PRINT_OUTPUT_LIMIT="${PRINT_OUTPUT_LIMIT:-6000}"

export OMNI_MATH_SPLIT="${OMNI_MATH_SPLIT:-test}"
export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
export OMNI_MATH_LOCAL_DATASET="${OMNI_MATH_LOCAL_DATASET:-}"
export OMNI_MATH_PARALLEL_BATCH_SIZE="$PARALLEL_BATCH_SIZE"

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
if [[ -z "${OMNI_MATH_RULE_ROOT:-}" && -d "/tmp/omni-math-rule/evaluation" ]]; then
    export OMNI_MATH_RULE_ROOT="/tmp/omni-math-rule"
else
    export OMNI_MATH_RULE_ROOT="${OMNI_MATH_RULE_ROOT:-}"
fi

shopt -s nullglob
SNAPSHOTS=("$SNAPSHOT_ROOT"/$SNAPSHOT_GLOB)
shopt -u nullglob

DIR_SNAPSHOTS=()
for snapshot in "${SNAPSHOTS[@]}"; do
    [[ -d "$snapshot" ]] && DIR_SNAPSHOTS+=("$snapshot")
done

if [[ ${#DIR_SNAPSHOTS[@]} -eq 0 ]]; then
    echo "ERROR: no snapshot directories matched: $SNAPSHOT_ROOT/$SNAPSHOT_GLOB"
    exit 1
fi

echo "══════════════════════════════════════════════════════════"
echo "  Omni-MATH snapshot inference"
echo "  Snapshot root : $SNAPSHOT_ROOT"
echo "  Matched dirs  : ${#DIR_SNAPSHOTS[@]}"
echo "  Batch exp     : $BATCH_EXPERIMENT"
echo "  Output root   : $OUTPUT_ROOT"
echo "  Split         : $OMNI_MATH_SPLIT"
echo "  Episodes      : $EPISODES"
echo "  Parallel batch: $PARALLEL_BATCH_SIZE"
echo "  Max tokens    : $MAX_TOKENS"
echo "  Eval method   : $EVAL_METHOD"
[[ -n "${OMNI_MATH_RULE_ROOT:-}" ]] && echo "  Rule root     : $OMNI_MATH_RULE_ROOT"
echo "  Judge model   : $JUDGE_MODEL"
echo "  LLM provider  : $LLM_PROVIDER"
echo "  LLM stream    : $LLM_STREAM"
echo "  Reasoning max : $OPENROUTER_REASONING_MAX_TOKENS"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID      : $MODEL_ID"
echo "══════════════════════════════════════════════════════════"
echo ""

for snapshot in "${DIR_SNAPSHOTS[@]}"; do
    name="$(basename "$snapshot")"
    experiment="${BATCH_EXPERIMENT}_${name}"

    echo "──────────────────────────────────────────────────────────"
    echo "Evaluating snapshot: $name"
    echo "Skills dir         : $snapshot"
    echo "Experiment         : $experiment"
    echo "──────────────────────────────────────────────────────────"

    SAVE_PROBLEMS_ARG=()
    if [[ -n "$SAVE_PROBLEMS" ]]; then
        SAVE_PROBLEMS_ARG=(--save-problems)
    fi
    PRINT_OUTPUTS_ARG=(--print-outputs)
    if [[ "$PRINT_OUTPUTS" == "0" || "$PRINT_OUTPUTS" == "false" || "$PRINT_OUTPUTS" == "False" ]]; then
        PRINT_OUTPUTS_ARG=(--no-print-outputs)
    fi

    python environment/tasks/omni_math/scripts/eval_omni_math_infer.py \
        --skills-dir "$snapshot" \
        --output-dir "$OUTPUT_ROOT/$name" \
        --episodes "$EPISODES" \
        --parallel-batch-size "$PARALLEL_BATCH_SIZE" \
        --max-tokens "$MAX_TOKENS" \
        --retry-max-tokens "$RETRY_MAX_TOKENS" \
        --eval-method "$EVAL_METHOD" \
        --judge-model "$JUDGE_MODEL" \
        --judge-max-tokens "$JUDGE_MAX_TOKENS" \
        --print-output-limit "$PRINT_OUTPUT_LIMIT" \
        "${PRINT_OUTPUTS_ARG[@]}" \
        "${SAVE_PROBLEMS_ARG[@]+"${SAVE_PROBLEMS_ARG[@]}"}"

    echo ""
done

echo "Done. Results are under agent-evolve/$OUTPUT_ROOT"
