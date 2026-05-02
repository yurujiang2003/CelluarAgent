#!/usr/bin/env bash
# run_baseline_textgrad.sh — TextGrad baseline on Terminal-Bench (full pipeline,
# cross-distribution: train on TB-1, select on TB-2 val18, report on TB-2 test70).
#
# Pipeline:
#   1. Train + on-the-fly val: TRAIN_EPISODES train rollouts on TB-1, batched
#      every BATCH_SIZE; intra-step val on val18 (18 OOD instances) every
#      EVAL_EVERY step. Best prompt is selected by best small-val score.
#   2. Final test eval on test70 (70 OOD instances) using
#      fewshots_repro/run_fewshots_benchmark.py as the unified entrypoint
#      (parallel + cached + same results.json schema as the other baselines).
#
# Resume: ${RUN_DIR}/episode_cache is the canonical resume mechanism (when
# the underlying runner honors --cache-dir; the directory is always created
# so consecutive baselines can share it).
#
# Pool routing relies on TerminalBenchAdapter pool names train / val18 /
# test70 (wired in textgrad_repro/benchmark_adapters.py::TerminalBenchAdapter).
# We pass them via env vars (TB_TRAIN_POOL / TB_EVAL_POOL) so the adapter
# can override its default pool resolution without us modifying the runner
# CLI for every baseline.
#
# Tunables (override via env):
#   RUN_NAME             default: textgrad_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   TRAIN_EPISODES       default: 8       (small TB-1 budget; override per study)
#   BATCH_SIZE           default: 2       (TB rollouts are slow, keep batches small)
#   MAX_STEPS            default: 4       (= TRAIN_EPISODES / BATCH_SIZE)
#   EVAL_EVERY           default: 1       (small val after every step)
#   SMALL_VAL_POOL       default: val18
#   SMALL_VAL_EPISODES   default: 18
#   FINAL_VAL_POOL       default: test70
#   FINAL_VAL_EPISODES   default: 70
#   MAX_TURNS            default: 50      (TB project default)
#   MAX_WORKERS          default: 15
#   BACKWARD_ENGINE      default: experimental:gpt-4o
#   SEED                 default: 42
#   SKIP_FINAL_VAL       default: 0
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
register_baseline_cleanup

TRAIN_EPISODES="${TRAIN_EPISODES:-8}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_STEPS="${MAX_STEPS:-4}"
EVAL_EVERY="${EVAL_EVERY:-1}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val18}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-18}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test70}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-70}"
MAX_TURNS="${MAX_TURNS:-50}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
BACKWARD_ENGINE="${BACKWARD_ENGINE:-experimental:gpt-4o}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  TextGrad baseline (Terminal-Bench, TB-1 train → TB-2 holdout)"
bal_log "  Run dir         : ${RUN_DIR}"
bal_log "  Train episodes  : ${TRAIN_EPISODES} (first N of TB-1 train pool)"
bal_log "  Batch / steps   : ${BATCH_SIZE} / ${MAX_STEPS}"
bal_log "  Small val pool  : ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep) every ${EVAL_EVERY} step(s)"
bal_log "  Final val pool  : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)  [SKIP=${SKIP_FINAL_VAL}]"
bal_log "  Eval workers    : ${MAX_WORKERS} (--eval-max-workers; train pool is serial in the local runner)"
bal_log "  Max turns       : ${MAX_TURNS}"
bal_log "  Backward engine : ${BACKWARD_ENGINE}"
bal_log "  Seed            : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${TB1_DATA_DIR}/train_instances.jsonl" "${TRAIN_EPISODES}"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/val_instances.jsonl" "0"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/test_instances.jsonl" "0"

# ─── Stage 1: train + on-the-fly small-val eval ──────────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_train"
mkdir -p "${STAGE1_DIR}/logs"
TB_TRAIN_POOL="train" \
TB_EVAL_POOL="${SMALL_VAL_POOL}" \
bal_run_python "${STAGE1_DIR}/logs/run.log" \
  python -u textgrad_repro/run_textgrad_benchmark.py \
    --benchmark terminal_bench \
    --backward-engine "${BACKWARD_ENGINE}" \
    --train-episodes "${TRAIN_EPISODES}" \
    --validation-episodes "${SMALL_VAL_EPISODES}" \
    --batch-size "${BATCH_SIZE}" \
    --max-steps "${MAX_STEPS}" \
    --eval-every "${EVAL_EVERY}" \
    --eval-episodes "${SMALL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --eval-max-workers "${MAX_WORKERS}" \
    --validation-revert \
    --output-dir "${RUN_DIR}" \
    --run-name "stage1_train" \
    --seed "${SEED}"

BEST_PROMPT_FILE="${STAGE1_DIR}/best_prompt.txt"

# ─── Stage 2: final test eval on test70 (unified fewshots entrypoint) ───────
if [[ "${SKIP_FINAL_VAL}" != "1" ]]; then
  if [[ ! -f "${BEST_PROMPT_FILE}" ]]; then
    bal_log "ERROR: best_prompt.txt missing at ${BEST_PROMPT_FILE}; cannot run stage 2."
    exit 1
  fi

  STAGE2_DIR="${RUN_DIR}/stage2_final_val"
  mkdir -p "${STAGE2_DIR}/logs"
  bal_run_python "${STAGE2_DIR}/logs/run.log" \
    python -u fewshots_repro/run_fewshots_benchmark.py \
      --benchmark terminal_bench \
      --pool "${FINAL_VAL_POOL}" \
      --eval-episodes "${FINAL_VAL_EPISODES}" \
      --max-turns "${MAX_TURNS}" \
      --fewshots-file "${BEST_PROMPT_FILE}" \
      --output-dir "${RUN_DIR}" \
      --run-name "stage2_final_val" \
      --seed "${SEED}"

  bal_summary "TextGrad baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "TextGrad baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/results.json" \
    "${BEST_PROMPT_FILE}"
fi
