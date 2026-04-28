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
# EVAL: any non-empty value routes to main.py::eval_run (frozen skills,
# no reflection/evolution). To disable, leave unset or empty — `EVAL=0` /
# `EVAL=false` still counts as set and triggers eval mode.
# When SKILLS_DIR is also set, learned skills from that dir are preloaded
# into the system prompt; without SKILLS_DIR, eval_run skips the preload.
EVAL="${EVAL:-}"

export OMNI_MATH_SPLIT="${OMNI_MATH_SPLIT:-test}"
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

if [[ -n "$EVAL" ]]; then
    CMD=(
        python main.py
        --eval
        --experiment "$EXPERIMENT"
        --task "omni_math"
        --episodes "$EPISODES"
        --max-turns "$MAX_TURNS"
    )
else
    CMD=(
        python main.py
        --evolve
        --experiment "$EXPERIMENT"
        --task "omni_math"
        --episodes "$EPISODES"
        --evolve-every "$EVOLVE_EVERY"
        --max-turns "$MAX_TURNS"
    )
fi

# --skills-dir applies to both modes (eval reads; evolve reads+writes).
if [[ -n "$SKILLS_DIR" ]]; then
    CMD+=(--skills-dir "$SKILLS_DIR")
fi

# Flags below only apply to --evolve; eval_run() ignores them.
if [[ -z "$EVAL" ]]; then
    if [[ -n "$SAVE_MESSAGES" ]]; then
        CMD+=(--save-messages)
    fi

    if [[ -n "$RESUME" ]]; then
        CMD+=(--resume)
    fi

    if [[ -n "$SNAPSHOT_SKILLS_DIR" ]]; then
        CMD+=(--snapshot-skills-dir "$SNAPSHOT_SKILLS_DIR")
    fi
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment  : $EXPERIMENT"
echo "  Task        : omni_math"
if [[ -n "$EVAL" ]]; then
  if [[ -n "$SKILLS_DIR" ]]; then
    echo "  Mode        : eval (frozen, preload learned)"
  else
    echo "  Mode        : eval (frozen, no preload — no SKILLS_DIR)"
  fi
else
  echo "  Mode        : evolve"
fi
echo "  Episodes    : $EPISODES"
[[ -z "$EVAL" ]] && echo "  Evolve every: $EVOLVE_EVERY"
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
[[ -z "$EVAL" && -n "${SNAPSHOT_SKILLS_DIR}" ]] && echo "  Snapshot to : ${SNAPSHOT_SKILLS_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
