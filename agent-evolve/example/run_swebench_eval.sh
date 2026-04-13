#!/usr/bin/env bash
# run_swebench_eval.sh — Evaluation-only run on SWE-Bench test set.
#
# Runs all test instances with the current (frozen) skill library.
# No reflection, no evolution, no skill changes.
# Outputs a summary with resolve rate + per-episode scores.
#
# Prerequisites:
#   - Local dataset prepared (test_instances.jsonl must exist):
#       python environment/tasks/swebench/scripts/prepare_swebench_dataset.py
#   - Docker images pre-pulled:
#       python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path environment/tasks/swebench/data/
#
# Usage:
#   bash example/run_swebench_eval.sh
#   PARALLEL=10 bash example/run_swebench_eval.sh
#   SKILLS_DIR=path/to/skills bash example/run_swebench_eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Normalize proxy env vars ─────────────────────────────────────────────────
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# ─── Local dataset detection ─────────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/swebench/data"
TEST_FILE="${LOCAL_DATA_DIR}/test_instances.jsonl"

if [[ ! -f "$TEST_FILE" ]]; then
  echo "ERROR: $TEST_FILE not found."
  echo "Run: python environment/tasks/swebench/scripts/prepare_swebench_dataset.py"
  exit 1
fi

export SWEBENCH_LOCAL_DATASET="${LOCAL_DATA_DIR}"
export SWEBENCH_DATASET_FILE="test_instances.jsonl"
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-1}"

# Count test instances for default episode count
TEST_COUNT=$(wc -l < "$TEST_FILE" | tr -d ' ')

# ─── Auto-detect subset/split from manifest ──────────────────────────────────
_MANIFEST="${LOCAL_DATA_DIR}/manifest.json"
if [[ -z "${SWEBENCH_SUBSET:-}" ]] && [[ -f "$_MANIFEST" ]]; then
  _auto_subset=$(python3 -c "import json; m=json.load(open('$_MANIFEST')); print(m.get('test',{}).get('subset','lite'))" 2>/dev/null || true)
  [[ -n "$_auto_subset" ]] && SWEBENCH_SUBSET="$_auto_subset"
fi
if [[ -z "${SWEBENCH_SPLIT:-}" ]] && [[ -f "$_MANIFEST" ]]; then
  _auto_split=$(python3 -c "import json; m=json.load(open('$_MANIFEST')); print(m.get('test',{}).get('split','test'))" 2>/dev/null || true)
  [[ -n "$_auto_split" ]] && SWEBENCH_SPLIT="$_auto_split"
fi

# ─── Parameters ──────────────────────────────────────────────────────────────
EXPERIMENT="${EXPERIMENT:-eval_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-${TEST_COUNT}}"
PARALLEL="${PARALLEL:-10}"
MAX_TURNS="${MAX_TURNS:-200}"

export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-test}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"
export SWEBENCH_PRUNE_IMAGES_BEFORE_RESET="${SWEBENCH_PRUNE_IMAGES_BEFORE_RESET:-0}"

# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  export OPENAI_BASE_URL
else
  unset OPENAI_BASE_URL 2>/dev/null || true
fi
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

# ─── Skills directory override ────────────────────────────────────────────────
SKILLS_ARGS=()
if [[ -n "${SKILLS_DIR:-}" ]]; then
  SKILLS_ARGS=(--skills-dir "$SKILLS_DIR")
fi

echo "══════════════════════════════════════════════════════════"
echo "  EVALUATION (frozen skills, no evolution)"
echo "  Experiment        : $EXPERIMENT"
echo "  Test instances    : $TEST_COUNT  (running first $EPISODES)"
echo "  Parallel workers  : $PARALLEL"
echo "  Max turns         : $MAX_TURNS"
echo "  Dataset file      : $SWEBENCH_DATASET_FILE"
echo "  Subset/Split      : ${SWEBENCH_SUBSET}/${SWEBENCH_SPLIT}"
echo "  Offline           : ${SWEBENCH_OFFLINE}"
echo "  LLM               : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
if [[ -n "${SKILLS_DIR:-}" ]]; then
  echo "  Skills dir        : ${SKILLS_DIR}"
else
  echo "  Skills dir        : (default — current learned skills)"
fi
echo "══════════════════════════════════════════════════════════"
echo ""

python main.py \
  --eval \
  --experiment "$EXPERIMENT" \
  --task "swebench" \
  --episodes "$EPISODES" \
  --max-turns "$MAX_TURNS" \
  --parallel-episodes "$PARALLEL" \
  "${SKILLS_ARGS[@]+"${SKILLS_ARGS[@]}"}"
