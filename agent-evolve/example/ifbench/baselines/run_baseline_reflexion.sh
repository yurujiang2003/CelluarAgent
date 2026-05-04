#!/usr/bin/env bash
# run_baseline_reflexion.sh — Reflexion baseline on IFBench.
#
# Reflexion has no train pool; it does per-task verbal RL with N trials
# and a rolling memory window of K reflections. We evaluate directly on
# the 100-prompt test pool — Reflexion does its own per-task selection
# via the trial loop, so it does not need a separate val pool. Tasks
# run in parallel via ``--task-max-workers``; the trial loop within a
# task remains sequential because trial N depends on trial N-1's
# reflection.
#
# IFBench's per-instruction pass/fail evidence (surfaced via the
# RuntimeTaskHandler.build_evidence hook) gives Reflexion an unusually
# rich critique signal — the agent learns *which* constraint it
# violated rather than just that the overall response failed.
#
# Tunables (override via env):
#   RUN_NAME             default: reflexion_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs_ifbench
#   FINAL_VAL_POOL       default: test
#   FINAL_VAL_EPISODES   default: 100
#   NUM_TRIALS           default: 3
#   MEMORY_WINDOW        default: 2
#   SUCCESS_THRESHOLD    default: 1.0
#   MAX_TURNS            default: 20
#   MAX_WORKERS          default: 15
#   REFLECTION_ENGINE    default: (uses MODEL_ID)
#   SEED                 default: 42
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

FINAL_VAL_POOL="${FINAL_VAL_POOL:-test}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-100}"
NUM_TRIALS="${NUM_TRIALS:-3}"
MEMORY_WINDOW="${MEMORY_WINDOW:-2}"
SUCCESS_THRESHOLD="${SUCCESS_THRESHOLD:-1.0}"
MAX_TURNS="${MAX_TURNS:-20}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
REFLECTION_ENGINE="${REFLECTION_ENGINE:-}"
SEED="${SEED:-42}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  Reflexion baseline (IFBench)"
bal_log "  Run dir          : ${RUN_DIR}"
bal_log "  Eval pool        : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)"
bal_log "  Trials per task  : ${NUM_TRIALS}    Memory window: ${MEMORY_WINDOW}"
bal_log "  Success threshold: ${SUCCESS_THRESHOLD}"
bal_log "  Task workers     : ${MAX_WORKERS}    (trials inside task: serial)"
bal_log "  Max turns        : ${MAX_TURNS}"
bal_log "  Reflection model : ${REFLECTION_ENGINE:-<MODEL_ID>}"
bal_log "  Seed             : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"
bal_resume_hint

REFLECTION_FLAG=()
[[ -n "${REFLECTION_ENGINE}" ]] && REFLECTION_FLAG+=(--reflection-engine "${REFLECTION_ENGINE}")

bal_run_python "${RUN_DIR}/logs/run.log" \
  python -u reflexion_repro/run_reflexion_benchmark.py \
    --benchmark ifbench \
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
