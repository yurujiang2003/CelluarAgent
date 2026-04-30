#!/usr/bin/env bash
# run_swebench_train.sh — Sequential training experiment on SWE-Bench.
#
# Runs `EPISODES` episodes sequentially from the local train set, evolving
# every `EVOLVE_EVERY`. No validation — probation mode.
#
# Prerequisites:
#   - Docker must be installed and running
#   - Prepare local data first (from agent-evolve/):
#       python environment/tasks/swebench/scripts/resplit_swebench_dataset.py
#       python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path environment/tasks/swebench/data/
#
# Usage:
#   bash example/swebench/run_swebench_train.sh
#   EPISODES=20 bash example/swebench/run_swebench_train.sh
#   RESUME=1 EXPERIMENT=<existing_name> bash example/swebench/run_swebench_train.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# Harness reads HF cache for dataset metadata during eval — stay fully offline.
# export HF_HUB_OFFLINE=1
# export HF_DATASETS_OFFLINE=1

# ─── Normalize proxy env vars (httpx requires scheme) ─────────────────────────
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  # socks:// → socks5://  (httpx only accepts socks5)
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  # bare host:port → http://host:port
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# ─── Experiment parameters ────────────────────────────────────────────────────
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
EXPERIMENT="${EXPERIMENT:-swebench_train_${_MODEL_SLUG}_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-100}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-100}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"
RESUME="${RESUME:-}"

# ─── Local dataset auto-detection ─────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/swebench/data"
if [[ -z "${SWEBENCH_LOCAL_DATASET:-}" ]] && [[ -f "${LOCAL_DATA_DIR}/train_instances.jsonl" ]]; then
  export SWEBENCH_LOCAL_DATASET="${LOCAL_DATA_DIR}"
  echo "Auto-detected local dataset at ${LOCAL_DATA_DIR}"
fi

if [[ -n "${SWEBENCH_LOCAL_DATASET:-}" ]] && [[ -z "${SWEBENCH_OFFLINE:-}" ]]; then
  export SWEBENCH_OFFLINE="1"
fi

# ─── Auto-detect subset/split from manifest ──────────────────────────────────
_MANIFEST="${LOCAL_DATA_DIR}/manifest.json"
if [[ -z "${SWEBENCH_SUBSET:-}" ]] && [[ -f "$_MANIFEST" ]]; then
  _auto_subset=$(python3 -c "import json; m=json.load(open('$_MANIFEST')); print(m.get('train',{}).get('subset','lite'))" 2>/dev/null || true)
  [[ -n "$_auto_subset" ]] && SWEBENCH_SUBSET="$_auto_subset"
fi
if [[ -z "${SWEBENCH_SPLIT:-}" ]] && [[ -f "$_MANIFEST" ]]; then
  _auto_split=$(python3 -c "import json; m=json.load(open('$_MANIFEST')); print(m.get('train',{}).get('split','test'))" 2>/dev/null || true)
  [[ -n "$_auto_split" ]] && SWEBENCH_SPLIT="$_auto_split"
fi

# ─── SWE-Bench-specific knobs ────────────────────────────────────────────────
export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-test}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-0}"
# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
# Empty OPENAI_BASE_URL must not be exported: OpenAI SDK treats "" as the base URL and
# httpx raises UnsupportedProtocol (missing http://). Unset means "use default API host".
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  export OPENAI_BASE_URL
else
  unset OPENAI_BASE_URL 2>/dev/null || true
fi
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

# ─── Build command ────────────────────────────────────────────────────────────
CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "swebench"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
    --max-turns "$MAX_TURNS"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

if [[ -n "$RESUME" ]]; then
    CMD+=(--resume)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment        : $EXPERIMENT"
echo "  Task              : swebench"
echo "  Episodes          : $EPISODES"
echo "  Evolve every      : $EVOLVE_EVERY"
echo "  Max turns         : $MAX_TURNS"
echo "  LLM provider      : ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID          : ${MODEL_ID}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  echo "  OpenAI base URL   : ${OPENAI_BASE_URL}"
else
  echo "  OpenAI base URL   : (unset — default api.openai.com; set OPENAI_BASE_URL for OpenRouter etc.)"
fi
echo "  ── SWE-Bench ──"
echo "  Subset            : ${SWEBENCH_SUBSET}"
echo "  Split             : ${SWEBENCH_SPLIT}"
echo "  Offline mode      : ${SWEBENCH_OFFLINE}"
if [[ -n "${SWEBENCH_LOCAL_DATASET:-}" ]]; then
  echo "  Local dataset     : ${SWEBENCH_LOCAL_DATASET}"
else
  echo "  Local dataset     : (none — loading from HuggingFace)"
fi
echo "  Command timeout   : ${SWEBENCH_TIMEOUT}s"
echo "  Container timeout : ${SWEBENCH_CONTAINER_TIMEOUT}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
