#!/usr/bin/env bash
# run_swebench.sh — Run an evolve experiment on SWE-Bench.
#
# Prerequisites:
#   - Docker must be installed and running
#   - SWE-Bench eval images are pulled automatically on first use
#   - HuggingFace `datasets` package installed (pip install datasets)
#
# Usage:
#   bash example/run_swebench.sh
#   EPISODES=5 EVOLVE_EVERY=5 bash example/run_swebench.sh
#   SWEBENCH_SUBSET=verified SWEBENCH_SPLIT=test bash example/run_swebench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters ────────────────────────────────────────────────────
EXPERIMENT="${EXPERIMENT:-swebench_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-5}"
EVOLVE_EVERY="${EVOLVE_EVERY:-1}"
MAX_TURNS="${MAX_TURNS:-200}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"

# ─── SWE-Bench-specific knobs ────────────────────────────────────────────────
export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-dev}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"

# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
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
echo "  ── SWE-Bench ──"
echo "  Subset            : ${SWEBENCH_SUBSET}"
echo "  Split             : ${SWEBENCH_SPLIT}"
echo "  Command timeout   : ${SWEBENCH_TIMEOUT}s"
echo "  Container timeout : ${SWEBENCH_CONTAINER_TIMEOUT}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
