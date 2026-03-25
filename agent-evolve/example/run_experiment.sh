#!/usr/bin/env bash
# run_experiment.sh — convenience wrapper for a monitored evolve run.
#
# Usage:
#   bash example/run_experiment.sh                   # use defaults
#   TASK="your task" EPISODES=20 bash example/run_experiment.sh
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
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
