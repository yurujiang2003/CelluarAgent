#!/usr/bin/env bash
# run_baseline_reflexion.sh — Reflexion baseline on SWE-Bench (full pipeline).
#
# Reflexion has no train pool; it does per-task verbal RL with N trials and
# a rolling memory window of K reflections. We evaluate directly on the
# 35-instance val_test35 pool. Tasks run in parallel via --task-max-workers;
# the trial loop *within* a task remains sequential because trial N depends
# on trial N-1's reflection.
#
# Tunables (override via env):
#   RUN_NAME             default: reflexion_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   FINAL_VAL_POOL       default: val_test35
#   FINAL_VAL_EPISODES   default: 35
#   NUM_TRIALS           default: 3
#   MEMORY_WINDOW        default: 2
#   SUCCESS_THRESHOLD    default: 1.0  (lower for partial-credit benchmarks)
#   MAX_TURNS            default: 100
#   MAX_WORKERS          default: 15   (parallel tasks; trials still serial)
#   REFLECTION_ENGINE    default: (uses MODEL_ID)
#   SEED                 default: 42
#
# Estimated runtime (15 min/task, 15 workers):
#   per task worst case   = 3 trials * 15 min = 45 min
#   35 tasks / 15 workers = 3 batches * 45 min ≈ 2.25 h
#   total (with early stops, often less)        ≈ 2.5 h
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="reflexion"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
RUN_NAME="$(sanitize_run_name "${RUN_NAME}")"
OUTPUT_DIR="${OUTPUT_DIR:-${BASELINE_OUTPUT_ROOT}/${BASELINE_NAME}}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"
BAL_RUN_LOG="${RUN_DIR}/logs/launcher.log"
register_baseline_cleanup

FINAL_VAL_POOL="${FINAL_VAL_POOL:-val_test35}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-35}"
NUM_TRIALS="${NUM_TRIALS:-3}"
MEMORY_WINDOW="${MEMORY_WINDOW:-2}"
SUCCESS_THRESHOLD="${SUCCESS_THRESHOLD:-1.0}"
MAX_TURNS="${MAX_TURNS:-100}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
REFLECTION_ENGINE="${REFLECTION_ENGINE:-}"
SEED="${SEED:-42}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  Reflexion baseline (SWE-Bench)"
bal_log "  Run dir          : ${RUN_DIR}"
bal_log "  Eval pool        : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)"
bal_log "  Trials per task  : ${NUM_TRIALS}    Memory window: ${MEMORY_WINDOW}"
bal_log "  Success threshold: ${SUCCESS_THRESHOLD}"
bal_log "  Task workers     : ${MAX_WORKERS}    (trials inside task: serial)"
bal_log "  Max turns        : ${MAX_TURNS}"
bal_log "  Reflection model : ${REFLECTION_ENGINE:-<MODEL_ID>}"
bal_log "  Seed             : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "0"

REFLECTION_FLAG=()
[[ -n "${REFLECTION_ENGINE}" ]] && REFLECTION_FLAG+=(--reflection-engine "${REFLECTION_ENGINE}")

bal_run_python "${RUN_DIR}/logs/run.log" \
  python -u reflexion_repro/run_reflexion_benchmark.py \
    --benchmark swebench \
    --pool "${FINAL_VAL_POOL}" \
    --eval-episodes "${FINAL_VAL_EPISODES}" \
    --num-trials "${NUM_TRIALS}" \
    --memory-window "${MEMORY_WINDOW}" \
    --success-threshold "${SUCCESS_THRESHOLD}" \
    --max-turns "${MAX_TURNS}" \
    --task-max-workers "${MAX_WORKERS}" \
    "${REFLECTION_FLAG[@]+"${REFLECTION_FLAG[@]}"}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${RUN_NAME}" \
    --cache-dir "${RUN_DIR}/episode_cache" \
    --seed "${SEED}"

bal_summary "Reflexion baseline finished" \
  "${RUN_DIR}/results.json"
