#!/usr/bin/env bash
# run_swebench_eval_retry.sh — Re-evaluate infrastructure-failed episodes.
#
# Reads retry_instances.jsonl (produced by collect_failed_episodes.py)
# and re-runs evaluation on just those instances.
#
# Workflow:
#   1. Run the full eval:  bash example/run_swebench_eval.sh
#   2. Collect failures:
#        python environment/tasks/swebench/scripts/collect_failed_episodes.py \
#            --experiment eval_20260415_164211
#   3. Retry:  bash example/run_swebench_eval_retry.sh
#
# Usage:
#   bash example/swebench/run_swebench_eval_retry.sh
#   PARALLEL=5 bash example/swebench/run_swebench_eval_retry.sh
#   RETRY_FILE=path/to/custom_retry.jsonl bash example/swebench/run_swebench_eval_retry.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# Harness reads HF cache for dataset metadata during eval — stay fully offline.
# export HF_HUB_OFFLINE=1
# export HF_DATASETS_OFFLINE=1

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

# ─── Locate retry file ──────────────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/swebench/data"
RETRY_FILE="${RETRY_FILE:-${LOCAL_DATA_DIR}/retry_instances.jsonl}"

if [[ ! -f "$RETRY_FILE" ]]; then
  echo "ERROR: $RETRY_FILE not found."
  echo ""
  echo "Generate it first:"
  echo "  python environment/tasks/swebench/scripts/collect_failed_episodes.py \\"
  echo "      --experiment <your_eval_experiment_name>"
  exit 1
fi

RETRY_COUNT=$(wc -l < "$RETRY_FILE" | tr -d ' ')
if [[ "$RETRY_COUNT" -eq 0 ]]; then
  echo "Retry file is empty — nothing to re-run."
  exit 0
fi

export SWEBENCH_LOCAL_DATASET="${LOCAL_DATA_DIR}"
export SWEBENCH_DATASET_FILE="retry_instances.jsonl"
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-1}"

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
if [[ -z "${MODEL_ID:-}" && -f ".env" ]]; then
  _env_model_id=$(python3 -c 'from pathlib import Path
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("MODEL_ID="):
        print(line.split("=", 1)[1].strip().strip("\"").strip("'"'"'"))
        break
' 2>/dev/null || true)
  [[ -n "$_env_model_id" ]] && MODEL_ID="$_env_model_id"
fi
export MODEL_ID="${MODEL_ID:-}"
_MODEL_SLUG=$(python3 -c 'import re,sys; print(re.sub(r"[^A-Za-z0-9._-]+", "_", sys.argv[1] or "default").strip("_") or "default")' "${MODEL_ID:-default}")
EXPERIMENT="${EXPERIMENT:-swebench_eval_retry_${_MODEL_SLUG}_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${RETRY_COUNT}"
PARALLEL="${PARALLEL:-${RETRY_COUNT}}"
MAX_TURNS="${MAX_TURNS:-100}"

export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-test}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"
# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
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
echo "  RETRY EVALUATION (infrastructure-failed episodes)"
echo "  Experiment        : $EXPERIMENT"
echo "  Retry instances   : $RETRY_COUNT  (from $RETRY_FILE)"
echo "  Parallel workers  : $PARALLEL"
echo "  Max turns         : $MAX_TURNS"
echo "  Dataset file      : $SWEBENCH_DATASET_FILE"
echo "  Subset/Split      : ${SWEBENCH_SUBSET}/${SWEBENCH_SPLIT}"
echo "  LLM               : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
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
