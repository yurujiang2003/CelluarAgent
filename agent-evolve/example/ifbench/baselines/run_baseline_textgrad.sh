#!/usr/bin/env bash
# run_baseline_textgrad.sh — TextGrad baseline on IFBench (full pipeline).
#
# Pipeline:
#   1. Train + on-the-fly val: 100 train episodes, batch_size=5,
#      max_steps=20, val=50 each step. Best prompt selected by best
#      val score (matches the SWE-Bench baseline pattern: val is the
#      selection set).
#   2. Final test eval on the 100-prompt test pool using
#      fewshots_repro/run_fewshots_benchmark.py as the unified entry —
#      this is the held-out number for the chosen best-on-val prompt.
#
# Resume: ${RUN_DIR}/episode_cache is the canonical resume mechanism.
#
# Tunables (override via env):
#   RUN_NAME            default: textgrad_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs_ifbench
#   TRAIN_EPISODES      default: 100
#   BATCH_SIZE          default: 5
#   MAX_STEPS           default: 20
#   EVAL_EVERY          default: 1
#   SMALL_VAL_POOL      default: val
#   SMALL_VAL_EPISODES  default: 50
#   FINAL_VAL_POOL      default: test
#   FINAL_VAL_EPISODES  default: 100
#   MAX_TURNS           default: 12
#   MAX_WORKERS         default: 15
#   BACKWARD_ENGINE     default: experimental:gpt-4o
#   SEED                default: 42
#   SKIP_FINAL_VAL      default: 0
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="textgrad"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
RUN_NAME="$(sanitize_run_name "${RUN_NAME}")"
OUTPUT_DIR="${OUTPUT_DIR:-${BASELINE_OUTPUT_ROOT}/${BASELINE_NAME}}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"
BAL_RUN_LOG="${RUN_DIR}/logs/launcher.log"

TRAIN_EPISODES="${TRAIN_EPISODES:-100}"
BATCH_SIZE="${BATCH_SIZE:-5}"
MAX_STEPS="${MAX_STEPS:-20}"
EVAL_EVERY="${EVAL_EVERY:-1}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-50}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-100}"
MAX_TURNS="${MAX_TURNS:-12}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
BACKWARD_ENGINE="${BACKWARD_ENGINE:-experimental:gpt-4o}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  TextGrad baseline (IFBench)"
bal_log "  Run dir         : ${RUN_DIR}"
bal_log "  Train episodes  : ${TRAIN_EPISODES} (first N of train pool)"
bal_log "  Batch / steps   : ${BATCH_SIZE} / ${MAX_STEPS}"
bal_log "  Small val pool  : ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep) every ${EVAL_EVERY} step(s)"
bal_log "  Final val pool  : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)  [SKIP=${SKIP_FINAL_VAL}]"
bal_log "  Workers         : train=${MAX_WORKERS} eval=${MAX_WORKERS}"
bal_log "  Max turns       : ${MAX_TURNS}"
bal_log "  Backward engine : ${BACKWARD_ENGINE}"
bal_log "  Seed            : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"
bal_resume_hint

# ─── Stage 1: train + on-the-fly small-val eval ──────────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_train"
mkdir -p "${STAGE1_DIR}/logs"
bal_run_python "${STAGE1_DIR}/logs/run.log" \
  python -u textgrad_repro/run_textgrad_benchmark.py \
    --benchmark ifbench \
    --backward-engine "${BACKWARD_ENGINE}" \
    --train-episodes "${TRAIN_EPISODES}" \
    --batch-size "${BATCH_SIZE}" \
    --max-steps "${MAX_STEPS}" \
    --eval-every "${EVAL_EVERY}" \
    --eval-episodes "${SMALL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --train-max-workers "${MAX_WORKERS}" \
    --eval-max-workers "${MAX_WORKERS}" \
    --validation-revert \
    --output-dir "${RUN_DIR}" \
    --run-name "stage1_train" \
    --cache-dir "${RUN_DIR}/episode_cache" \
    --seed "${SEED}"

BEST_PROMPT_FILE="${STAGE1_DIR}/best_prompt.txt"

# ─── Stage 2: final test eval ────────────────────────────────────────────────
if [[ "${SKIP_FINAL_VAL}" != "1" ]]; then
  if [[ ! -f "${BEST_PROMPT_FILE}" ]]; then
    bal_log "ERROR: best_prompt.txt missing at ${BEST_PROMPT_FILE}; cannot run stage 2."
    exit 1
  fi

  STAGE2_DIR="${RUN_DIR}/stage2_final_val"
  mkdir -p "${STAGE2_DIR}/logs"
  bal_run_python "${STAGE2_DIR}/logs/run.log" \
    python -u fewshots_repro/run_fewshots_benchmark.py \
      --benchmark ifbench \
      --pool "${FINAL_VAL_POOL}" \
      --eval-episodes "${FINAL_VAL_EPISODES}" \
      --max-turns "${MAX_TURNS}" \
      --max-workers "${MAX_WORKERS}" \
      --fewshots-file "${BEST_PROMPT_FILE}" \
      --output-dir "${RUN_DIR}" \
      --run-name "stage2_final_val" \
      --cache-dir "${RUN_DIR}/episode_cache" \
      --seed "${SEED}"

  bal_summary "TextGrad baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "TextGrad baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/results.json" \
    "${BEST_PROMPT_FILE}"
fi
