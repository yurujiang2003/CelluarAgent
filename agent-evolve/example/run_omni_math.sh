#!/usr/bin/env bash
# run_omni_math.sh — Run an evolve experiment on Omni-MATH.
#
# Usage:
#   bash example/run_omni_math.sh
#   EPISODES=5 EVOLVE_EVERY=5 bash example/run_omni_math.sh
#   OMNI_MATH_LOCAL_DATASET=environment/tasks/omni_math/dataset bash example/run_omni_math.sh
set -euo pipefail
cd "$(dirname "$0")/.."

EXPERIMENT="${EXPERIMENT:-omni_math_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-100}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-20}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"
RESUME="${RESUME:-}"
SKILLS_DIR="${SKILLS_DIR:-}"
SNAPSHOT_SKILLS_DIR="${SNAPSHOT_SKILLS_DIR:-}"

export OMNI_MATH_SPLIT="${OMNI_MATH_SPLIT:-test}"
if [[ "${OMNI_MATH_SPLIT}" != "train" && "${OMNI_MATH_SPLIT}" != "test" ]]; then
  echo "ERROR: OMNI_MATH_SPLIT must be 'train' or 'test', got '${OMNI_MATH_SPLIT}'"
  exit 2
fi
export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
export OMNI_MATH_LOCAL_DATASET="${OMNI_MATH_LOCAL_DATASET:-}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "omni_math"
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

if [[ -n "$SKILLS_DIR" ]]; then
    CMD+=(--skills-dir "$SKILLS_DIR")
fi

if [[ -n "$SNAPSHOT_SKILLS_DIR" ]]; then
    CMD+=(--snapshot-skills-dir "$SNAPSHOT_SKILLS_DIR")
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment  : $EXPERIMENT"
echo "  Task        : omni_math"
echo "  Episodes    : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
echo "  Max turns   : $MAX_TURNS"
echo "  LLM provider: ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID    : ${MODEL_ID}"
echo "  ── Omni-MATH ──"
echo "  Split       : ${OMNI_MATH_SPLIT}"
echo "  Dataset     : ${OMNI_MATH_DATASET}"
echo "  Seed        : ${OMNI_MATH_SEED}"
echo "  Shuffle     : ${OMNI_MATH_SHUFFLE}"
[[ -n "${OMNI_MATH_LOCAL_DATASET:-}" ]] && echo "  Local data  : ${OMNI_MATH_LOCAL_DATASET}"
[[ -n "${SKILLS_DIR}" ]] && echo "  Skills dir  : ${SKILLS_DIR}"
[[ -n "${SNAPSHOT_SKILLS_DIR}" ]] && echo "  Snapshot to : ${SNAPSHOT_SKILLS_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
