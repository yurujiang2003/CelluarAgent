#!/usr/bin/env bash
# run_experiment.sh — convenience wrapper for a monitored evolve run.
#
# Usage:
#   bash example/run_experiment.sh                   # use defaults
#   TASK="your task" EPISODES=20 bash example/run_experiment.sh
#   TASK="stepgame" EPISODES=20 bash example/run_experiment.sh
#   TASK="stepgame:test" EPISODES=20 STEPGAME_SEED=0 bash example/run_experiment.sh
#
# Edit the variables below to configure your experiment.
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters (override via environment) ─────────────────────────
EXPERIMENT="${EXPERIMENT:-exp_$(date +%Y%m%d_%H%M%S)}"
TASK="${TASK:-Solve the given problem.}"
EPISODES="${EPISODES:-10}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"   # set to "1" to persist full message history
# StepGame auto-mode knobs (used when TASK starts with "stepgame")
STEPGAME_SPLIT="${STEPGAME_SPLIT:-validation}"
STEPGAME_SEED="${STEPGAME_SEED:-0}"
STEPGAME_SHUFFLE="${STEPGAME_SHUFFLE:-1}"

# ─── Build command ────────────────────────────────────────────────────────────
CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "$TASK"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment : $EXPERIMENT"
echo "  Task       : $TASK"
echo "  Episodes   : $EPISODES"
echo "  Evolve every: $EVOLVE_EVERY"
if [[ "$TASK" == stepgame* ]]; then
    echo "  StepGame split: ${STEPGAME_SPLIT} (or suffix in TASK like stepgame:test)"
    echo "  StepGame seed : ${STEPGAME_SEED}"
    echo "  StepGame shuffle: ${STEPGAME_SHUFFLE}"
fi
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
