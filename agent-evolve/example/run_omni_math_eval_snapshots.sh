#!/usr/bin/env bash
# run_omni_math_eval_snapshots.sh — Run inference for every Omni-MATH skill snapshot.
#
# Usage:
#   bash example/run_omni_math_eval_snapshots.sh ../omni_math_20260422_132834/skill_files
#   EPISODES=50 MAX_TOKENS=8192 PARALLEL_BATCH_SIZE=8 bash example/run_omni_math_eval_snapshots.sh /abs/path/to/skill_files
#   SNAPSHOT_GLOB='00*_after_cycle_*' bash example/run_omni_math_eval_snapshots.sh ../run/skill_files
#
# Each subdirectory under skill_files is loaded as preloaded learned-skill
# context and run by direct inference. For Omni-MATH, this script first scores
# every snapshot on a validation slice, then runs the remaining test slice only
# for the validation winner(s). Ties on validation are all advanced to test.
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
VALIDATION_EPISODES="${VALIDATION_EPISODES:-10}"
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
echo "  Validation    : $VALIDATION_EPISODES"
echo "  Test          : $(( EPISODES > VALIDATION_EPISODES ? EPISODES - VALIDATION_EPISODES : 0 ))"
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

if (( VALIDATION_EPISODES < 0 )); then
    echo "ERROR: VALIDATION_EPISODES must be non-negative"
    exit 1
fi

if (( EPISODES <= 0 )); then
    echo "ERROR: EPISODES must be positive"
    exit 1
fi

if (( VALIDATION_EPISODES > EPISODES )); then
    VALIDATION_EPISODES="$EPISODES"
fi

TEST_EPISODES=$((EPISODES - VALIDATION_EPISODES))
VALIDATION_SCORES_FILE="$OUTPUT_ROOT/validation_scores.tsv"
TEST_WINNERS_FILE="$OUTPUT_ROOT/test_winners.txt"
FINAL_SUMMARY_FILE="$OUTPUT_ROOT/final_selection_summary.json"
mkdir -p "$OUTPUT_ROOT"
: > "$VALIDATION_SCORES_FILE"

run_snapshot_eval() {
    local snapshot="$1"
    local stage="$2"
    local start_index="$3"
    local episodes="$4"
    local name experiment stage_output_dir
    name="$(basename "$snapshot")"
    experiment="${BATCH_EXPERIMENT}_${stage}_${name}"
    stage_output_dir="$OUTPUT_ROOT/${stage}/${name}"

    echo "──────────────────────────────────────────────────────────"
    echo "Evaluating snapshot: $name"
    echo "Stage              : $stage"
    echo "Skills dir         : $snapshot"
    echo "Experiment         : $experiment"
    echo "Start/Episodes     : $start_index / $episodes"
    echo "Output dir         : $stage_output_dir"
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
        --output-dir "$stage_output_dir" \
        --episodes "$episodes" \
        --start-index "$start_index" \
        --parallel-batch-size "$PARALLEL_BATCH_SIZE" \
        --max-tokens "$MAX_TOKENS" \
        --retry-max-tokens "$RETRY_MAX_TOKENS" \
        --eval-method "$EVAL_METHOD" \
        --judge-model "$JUDGE_MODEL" \
        --judge-max-tokens "$JUDGE_MAX_TOKENS" \
        --print-output-limit "$PRINT_OUTPUT_LIMIT" \
        "${PRINT_OUTPUTS_ARG[@]}" \
        "${SAVE_PROBLEMS_ARG[@]+"${SAVE_PROBLEMS_ARG[@]}"}"
}

for snapshot in "${DIR_SNAPSHOTS[@]}"; do
    name="$(basename "$snapshot")"
    run_snapshot_eval "$snapshot" "validation" 0 "$VALIDATION_EPISODES"
    accuracy="$(python - <<'PY' "$OUTPUT_ROOT/validation/$name/summary.json"
import json, sys
path = sys.argv[1]
data = json.load(open(path, encoding="utf-8"))
print(data.get("accuracy", 0.0))
PY
)"
    printf '%s\t%s\n' "$name" "$accuracy" >> "$VALIDATION_SCORES_FILE"
    echo ""
done

BEST_ACCURACY="$(python - <<'PY' "$VALIDATION_SCORES_FILE"
import math, sys
best = -math.inf
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        _, score = line.rstrip("\n").split("\t")
        best = max(best, float(score))
print(0.0 if best == -math.inf else best)
PY
)"

python - <<'PY' "$VALIDATION_SCORES_FILE" "$BEST_ACCURACY" "$TEST_WINNERS_FILE"
import math, sys
scores_path, best_raw, out_path = sys.argv[1:4]
best = float(best_raw)
winners = []
with open(scores_path, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        name, score = line.rstrip("\n").split("\t")
        if math.isclose(float(score), best, rel_tol=1e-12, abs_tol=1e-12):
            winners.append(name)
with open(out_path, "w", encoding="utf-8") as f:
    for item in winners:
        f.write(item + "\n")
PY

echo "Validation ranking:"
cat "$VALIDATION_SCORES_FILE"
echo "Selected for test (best validation=${BEST_ACCURACY}):"
cat "$TEST_WINNERS_FILE"
echo ""

if (( TEST_EPISODES > 0 )); then
    while IFS= read -r winner; do
        [[ -z "$winner" ]] && continue
        run_snapshot_eval "$SNAPSHOT_ROOT/$winner" "test" "$VALIDATION_EPISODES" "$TEST_EPISODES"
        echo ""
    done < "$TEST_WINNERS_FILE"
fi

python - <<'PY' "$OUTPUT_ROOT" "$VALIDATION_SCORES_FILE" "$TEST_WINNERS_FILE" "$FINAL_SUMMARY_FILE" "$VALIDATION_EPISODES" "$TEST_EPISODES"
import json, os, sys
output_root, scores_file, winners_file, final_summary_file, val_eps, test_eps = sys.argv[1:7]
scores = {}
with open(scores_file, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        name, score = line.rstrip("\n").split("\t")
        scores[name] = float(score)
winners = [line.strip() for line in open(winners_file, encoding="utf-8") if line.strip()]
summary = {
    "validation_episodes": int(val_eps),
    "test_episodes": int(test_eps),
    "validation_scores": scores,
    "selected_for_test": winners,
    "test_runs": {},
}
for winner in winners:
    path = os.path.join(output_root, "test", winner, "summary.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            summary["test_runs"][winner] = json.load(f)
with open(final_summary_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"final_summary={final_summary_file}")
PY

echo "Done. Results are under agent-evolve/$OUTPUT_ROOT"
