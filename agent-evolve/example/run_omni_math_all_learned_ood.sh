#!/usr/bin/env bash
# run_omni_math_all_learned_ood.sh — Local-only OOD eval for every Omni-MATH learned-skill snapshot.
#
# Usage:
#   bash example/run_omni_math_all_learned_ood.sh
#   EPISODES=50 PARALLEL_BATCH_SIZE=8 bash example/run_omni_math_all_learned_ood.sh
#   SKILL_FILES_ROOT=/abs/path/to/skill_files bash example/run_omni_math_all_learned_ood.sh
#
# Common controls:
#   BENCHMARKS="math aime olympiadbench numinamath svamp" # choose benchmarks
#   SNAPSHOT_GLOB="00*_after_cycle_*" # choose snapshots
#   SNAPSHOT_EVERY=10                # evaluate 0000, 0010, 0020, ...
#   EPISODES=50                      # samples per benchmark per snapshot
#   PARALLEL_BATCH_SIZE=4            # concurrent questions inside each run
#   MAX_TOKENS=1028                  # solver response token budget
#   OOD_DATASET_DIR=environment/tasks/omni_math/ood_dataset
#   <BENCHMARK>_LOCAL_DATASET=/abs/path/to/file.jsonl
#   PRINT_OUTPUTS=0                  # less noisy logs
set -euo pipefail

cd "$(dirname "$0")/.."

DEFAULT_SKILL_FILES_ROOT="../omni_math_20260422_132834/skill_files"
SKILL_FILES_ROOT="${SKILL_FILES_ROOT:-${1:-$DEFAULT_SKILL_FILES_ROOT}}"

if [[ "$SKILL_FILES_ROOT" != /* ]]; then
    SKILL_FILES_ROOT="$(cd "$OLDPWD" && cd "$(dirname "$SKILL_FILES_ROOT")" && pwd)/$(basename "$SKILL_FILES_ROOT")"
fi

if [[ ! -d "$SKILL_FILES_ROOT" ]]; then
    echo "ERROR: skill_files root not found: $SKILL_FILES_ROOT"
    exit 1
fi

export BENCHMARKS="${BENCHMARKS:-math aime olympiadbench numinamath svamp}"
export EPISODES="${EPISODES:-50}"
export PARALLEL_BATCH_SIZE="${PARALLEL_BATCH_SIZE:-4}"
export MAX_TOKENS="${MAX_TOKENS:-1028}"
export EVAL_METHOD="${EVAL_METHOD:-local}"
export SNAPSHOT_GLOB="${SNAPSHOT_GLOB:-*}"
export SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-10}"
export OOD_DATASET_DIR="${OOD_DATASET_DIR:-environment/tasks/omni_math/ood_dataset}"
export PRINT_OUTPUTS="${PRINT_OUTPUTS:-0}"
export BATCH_EXPERIMENT="${BATCH_EXPERIMENT:-omni_math_all_learned_ood_$(date +%Y%m%d_%H%M%S)}"

echo "══════════════════════════════════════════════════════════"
echo "  Omni-MATH learned-skill OOD sweep"
echo "  Skill files root : $SKILL_FILES_ROOT"
echo "  Snapshot glob    : $SNAPSHOT_GLOB"
echo "  Snapshot every   : $SNAPSHOT_EVERY"
echo "  Benchmarks       : $BENCHMARKS"
echo "  Episodes         : $EPISODES"
echo "  Parallel batch   : $PARALLEL_BATCH_SIZE"
echo "  Max tokens       : $MAX_TOKENS"
echo "  OOD data dir     : $OOD_DATASET_DIR"
echo "  Eval method      : $EVAL_METHOD"
echo "  Print outputs    : $PRINT_OUTPUTS"
echo "  Batch experiment : $BATCH_EXPERIMENT"
echo "══════════════════════════════════════════════════════════"
echo ""

bash example/run_math_ood_eval_snapshots.sh "$SKILL_FILES_ROOT"
