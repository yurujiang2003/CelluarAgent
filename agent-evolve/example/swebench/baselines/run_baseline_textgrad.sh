#!/usr/bin/env bash
# run_baseline_textgrad.sh — TextGrad baseline on SWE-Bench (full pipeline).
#
# Pipeline:
#   1. Train + on-the-fly val: 100 train episodes, batch_size=5, max_steps=20,
#      val_mini=10 each step. Best prompt is selected by best val_mini score.
#   2. Final test eval on the full val pool (50 instances) using
#      fewshots_repro/run_fewshots_benchmark.py as the unified entrypoint
#      (parallel + cached + same results.json schema as the other baselines).
#
# Resume: ${RUN_DIR}/episode_cache is the canonical resume mechanism.
# Re-running the script picks up at the next un-cached (pool, ep, prompt)
# triple. The TextGrad runner also writes results.json + status.json
# incrementally so partial state survives crashes.
#
# Tunables (override via env):
#   RUN_NAME            default: textgrad_${MODEL_SLUG}_${TIMESTAMP}
#   TRAIN_EPISODES      default: 100
#   BATCH_SIZE          default: 5      (5 train ep per evolve step)
#   MAX_STEPS           default: 20     (= TRAIN_EPISODES / BATCH_SIZE)
#   EVAL_EVERY          default: 1      (val_mini after every step)
#   VAL_MINI_EPISODES   default: 10
#   FINAL_VAL_EPISODES  default: 50
#   MAX_TURNS           default: 100
#   MAX_WORKERS         default: 10
#   BACKWARD_ENGINE     default: experimental:gpt-4o
#   SEED                default: 42
#   SKIP_FINAL_VAL      default: 0
#
# Estimated runtime (15 min/task, 10 workers):
#   train+eval per step  (5 train || + 10 val_mini ||)  ≈ 30 min
#   total train+eval     20 steps * 30 min  ≈ 10 h
#   final val (50 ep)    ≈ 1.25 h
#   total                ≈ 11.5 h
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="textgrad"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/textgrad_runs}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"

TRAIN_EPISODES="${TRAIN_EPISODES:-100}"
BATCH_SIZE="${BATCH_SIZE:-5}"
MAX_STEPS="${MAX_STEPS:-20}"
EVAL_EVERY="${EVAL_EVERY:-1}"
VAL_MINI_EPISODES="${VAL_MINI_EPISODES:-10}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-50}"
MAX_TURNS="${MAX_TURNS:-100}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
BACKWARD_ENGINE="${BACKWARD_ENGINE:-experimental:gpt-4o}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  TextGrad baseline (SWE-Bench)"
bal_log "  Run dir         : ${RUN_DIR}"
bal_log "  Train episodes  : ${TRAIN_EPISODES} (first N of train pool)"
bal_log "  Batch / steps   : ${BATCH_SIZE} / ${MAX_STEPS}"
bal_log "  Val_mini ep     : ${VAL_MINI_EPISODES} every ${EVAL_EVERY} step(s)"
bal_log "  Final val ep    : ${FINAL_VAL_EPISODES}    (SKIP_FINAL_VAL=${SKIP_FINAL_VAL})"
bal_log "  Workers (train) : ${MAX_WORKERS}"
bal_log "  Workers (eval)  : ${MAX_WORKERS}"
bal_log "  Max turns       : ${MAX_TURNS}"
bal_log "  Backward engine : ${BACKWARD_ENGINE}"
bal_log "  Seed            : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${LOCAL_DATA_DIR}/train_instances.jsonl" "${TRAIN_EPISODES}"
preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "${FINAL_VAL_EPISODES}"

# ─── Stage 1: train + on-the-fly val_mini eval ───────────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_train"
mkdir -p "${STAGE1_DIR}/logs"
bal_log "Stage 1: train + val_mini (best prompt selected by val_mini score)"
SWEBENCH_TRAIN_POOL=train \
SWEBENCH_EVAL_POOL=val_mini \
python -u textgrad_repro/run_textgrad_benchmark.py \
  --benchmark swebench \
  --backward-engine "${BACKWARD_ENGINE}" \
  --train-episodes "${TRAIN_EPISODES}" \
  --batch-size "${BATCH_SIZE}" \
  --max-steps "${MAX_STEPS}" \
  --eval-every "${EVAL_EVERY}" \
  --eval-episodes "${VAL_MINI_EPISODES}" \
  --max-turns "${MAX_TURNS}" \
  --train-max-workers "${MAX_WORKERS}" \
  --eval-max-workers "${MAX_WORKERS}" \
  --validation-revert \
  --output-dir "${OUTPUT_DIR}" \
  --run-name "${RUN_NAME}/stage1_train" \
  --cache-dir "${RUN_DIR}/episode_cache" \
  --seed "${SEED}" \
  2>&1 | tee -a "${STAGE1_DIR}/logs/run.log"

BEST_PROMPT_FILE="${STAGE1_DIR}/best_prompt.txt"

# ─── Stage 2: final val on the full 50-instance val pool ─────────────────────
if [[ "${SKIP_FINAL_VAL}" != "1" ]]; then
  if [[ ! -f "${BEST_PROMPT_FILE}" ]]; then
    bal_log "ERROR: best_prompt.txt missing at ${BEST_PROMPT_FILE}; cannot run stage 2."
    exit 1
  fi

  STAGE2_DIR="${RUN_DIR}/stage2_final_val"
  mkdir -p "${STAGE2_DIR}/logs"
  bal_log "Stage 2: final val on full val pool (${FINAL_VAL_EPISODES} ep, workers=${MAX_WORKERS})"
  SWEBENCH_EVAL_POOL=val \
  python -u fewshots_repro/run_fewshots_benchmark.py \
    --benchmark swebench \
    --pool eval \
    --eval-episodes "${FINAL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --max-workers "${MAX_WORKERS}" \
    --fewshots-file "${BEST_PROMPT_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${RUN_NAME}/stage2_final_val" \
    --cache-dir "${RUN_DIR}/episode_cache" \
    --seed "${SEED}" \
    2>&1 | tee -a "${STAGE2_DIR}/logs/run.log"

  bal_summary "TextGrad baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "TextGrad baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/results.json" \
    "${BEST_PROMPT_FILE}"
fi
