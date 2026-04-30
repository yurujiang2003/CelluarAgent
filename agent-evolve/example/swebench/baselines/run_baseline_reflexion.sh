#!/usr/bin/env bash
# run_baseline_reflexion.sh — Reflexion baseline on SWE-Bench (full pipeline).
#
# Reflexion has no train pool; it does per-task verbal RL with N trials and a
# rolling memory window of K reflections. We evaluate directly on the full
# val pool. Tasks run in parallel via --task-max-workers; the trial loop
# *within* a task remains sequential because trial N depends on trial N-1's
# reflection.
#
# Tunables (override via env):
#   RUN_NAME            default: reflexion_${MODEL_SLUG}_${TIMESTAMP}
#   FINAL_VAL_EPISODES  default: 50
#   NUM_TRIALS          default: 3
#   MEMORY_WINDOW       default: 2
#   SUCCESS_THRESHOLD   default: 1.0  (lower for partial-credit benchmarks)
#   MAX_TURNS           default: 100
#   MAX_WORKERS         default: 10   (parallel tasks; trials still serial)
#   REFLECTION_ENGINE   default: (uses MODEL_ID)
#   SEED                default: 42
#
# Estimated runtime (15 min/task, 10 workers):
#   per task worst case   = 3 trials * 15 min = 45 min
#   50 tasks / 10 workers = 5 batches * 45 min ≈ 3.75 h
#   total                                      ≈ 4 h
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="reflexion"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/reflexion_runs}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"

FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-50}"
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
bal_log "  Eval pool        : val (${FINAL_VAL_EPISODES} ep)"
bal_log "  Trials per task  : ${NUM_TRIALS}    Memory window: ${MEMORY_WINDOW}"
bal_log "  Success threshold: ${SUCCESS_THRESHOLD}"
bal_log "  Task workers     : ${MAX_WORKERS}    (trials inside task: serial)"
bal_log "  Max turns        : ${MAX_TURNS}"
bal_log "  Reflection model : ${REFLECTION_ENGINE:-<MODEL_ID>}"
bal_log "  Seed             : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "${FINAL_VAL_EPISODES}"

REFLECTION_FLAG=()
[[ -n "${REFLECTION_ENGINE}" ]] && REFLECTION_FLAG+=(--reflection-engine "${REFLECTION_ENGINE}")

bal_log "Running Reflexion (resume-aware via per-episode JSON snapshots) ..."
SWEBENCH_EVAL_POOL=val \
python -u reflexion_repro/run_reflexion_benchmark.py \
  --benchmark swebench \
  --pool val \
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
  --seed "${SEED}" \
  2>&1 | tee -a "${RUN_DIR}/logs/run.log"

bal_summary "Reflexion baseline finished" \
  "${RUN_DIR}/results.json"
