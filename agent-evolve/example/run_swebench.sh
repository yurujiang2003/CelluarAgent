#!/usr/bin/env bash
# run_swebench.sh — Run an evolve experiment on SWE-Bench.
#
# Prerequisites:
#   - Docker must be installed and running
#   - For offline mode (recommended): run the preparation scripts first:
#       python environment/tasks/swebench/scripts/prepare_swebench_dataset.py --subset lite --sample-size 100
#       python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path environment/tasks/swebench/data/
#   - For online mode: HuggingFace `datasets` package installed (pip install datasets)
#
# Usage:
#   bash example/run_swebench.sh                                    # offline (if data/ exists)
#   SWEBENCH_OFFLINE=0 bash example/run_swebench.sh                 # force online
#   EPISODES=5 EVOLVE_EVERY=5 bash example/run_swebench.sh
#   SWEBENCH_SUBSET=verified SWEBENCH_SPLIT=test bash example/run_swebench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters ────────────────────────────────────────────────────
EXPERIMENT="${EXPERIMENT:-swebench_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-32}"
EVOLVE_EVERY="${EVOLVE_EVERY:-4}"
MAX_TURNS="${MAX_TURNS:-200}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

# ─── Local dataset auto-detection ─────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/swebench/data"
if [[ -z "${SWEBENCH_LOCAL_DATASET:-}" ]] && [[ -f "${LOCAL_DATA_DIR}/train_instances.jsonl" ]]; then
  export SWEBENCH_LOCAL_DATASET="${LOCAL_DATA_DIR}"
  echo "Auto-detected local dataset at ${LOCAL_DATA_DIR}"
fi

if [[ -n "${SWEBENCH_LOCAL_DATASET:-}" ]] && [[ -z "${SWEBENCH_OFFLINE:-}" ]]; then
  export SWEBENCH_OFFLINE="1"
fi

# ─── SWE-Bench-specific knobs ────────────────────────────────────────────────
export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-dev}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-0}"
export SWEBENCH_PRUNE_IMAGES_BEFORE_RESET="${SWEBENCH_PRUNE_IMAGES_BEFORE_RESET:-0}"
# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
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
