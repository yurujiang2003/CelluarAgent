#!/usr/bin/env bash
# run_baseline_evoprompt.sh — EvoPrompt-DE baseline on Terminal-Bench (full
# pipeline, cross-distribution: train on TB-1, select on TB-2 val18, report
# on TB-2 test70).
#
# Pipeline:
#   1. Initial population fitness on TB-1 train pool (pop * fitness_k
#      rollouts).
#   2. DE loop for num_generations generations.
#   3. Val selection: run each final-pop prompt on the small val pool
#      (val18, 18 ep). Best-on-val18 prompt wins.
#   4. Final eval on test70 (70 ep) via fewshots_repro/run_fewshots_benchmark.py
#      for unified results.json.
#
# Tunables (override via env):
#   RUN_NAME             default: evoprompt_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   POP_SIZE             default: 4
#   NUM_GENERATIONS      default: 4
#   FITNESS_K            default: 5      (5 train ep per fitness call)
#                                          total train rollouts = (1+T)*N*K
#   SMALL_VAL_POOL       default: val18
#   SMALL_VAL_EPISODES   default: 18
#   FINAL_VAL_POOL       default: test70
#   FINAL_VAL_EPISODES   default: 70
#   MAX_TURNS            default: 50      (TB project default)
#   MAX_WORKERS          default: 15
#   SEED                 default: 42
#   SKIP_FINAL_VAL       default: 0
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="evoprompt"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
RUN_NAME="$(sanitize_run_name "${RUN_NAME}")"
OUTPUT_DIR="${OUTPUT_DIR:-${BASELINE_OUTPUT_ROOT}/${BASELINE_NAME}}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"
BAL_RUN_LOG="${RUN_DIR}/logs/launcher.log"
register_baseline_cleanup

POP_SIZE="${POP_SIZE:-4}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
FITNESS_K="${FITNESS_K:-5}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val18}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-18}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test70}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-70}"
MAX_TURNS="${MAX_TURNS:-50}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

# EvoPrompt's `--eval-pool` arg is restricted to {val,test,full} until the
# adapter widening lands. We route the actual pool selection via the
# TB_EVAL_POOL env var (read by the adapter to map onto val18/test70 view
# dirs); the `--eval-pool` arg is just the in-runner label and defaults to
# "val" so argparse doesn't reject it. Override EVOPROMPT_EVAL_POOL_ARG once
# the runner accepts val18/test70 directly.
EVOPROMPT_EVAL_POOL_ARG="${EVOPROMPT_EVAL_POOL_ARG:-val}"

TRAIN_TOTAL=$(( (1 + NUM_GENERATIONS) * POP_SIZE * FITNESS_K ))
preflight_count=$(( TRAIN_TOTAL > 100 ? 100 : TRAIN_TOTAL ))

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  EvoPrompt-DE baseline (Terminal-Bench, TB-1 train → TB-2 holdout)"
bal_log "  Run dir          : ${RUN_DIR}"
bal_log "  Pop / Gens / K   : ${POP_SIZE} / ${NUM_GENERATIONS} / ${FITNESS_K}"
bal_log "  Total train ep   : (1+T)*N*K = ${TRAIN_TOTAL}"
bal_log "  Small val pool   : ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep) per prompt"
bal_log "  Final val pool   : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)  [SKIP=${SKIP_FINAL_VAL}]"
bal_log "  Workers          : runner-controlled (no worker flag in local CLI)"
bal_log "  EvoPrompt --eval-pool arg: ${EVOPROMPT_EVAL_POOL_ARG} (actual pool routed via TB_EVAL_POOL)"
bal_log "  Max turns        : ${MAX_TURNS}"
bal_log "  Seed             : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${TB1_DATA_DIR}/train_instances.jsonl" "${preflight_count}"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/val_instances.jsonl" "0"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/test_instances.jsonl" "0"

# ─── Stage 1: DE evolution + small-val selection on val18 ────────────────────
# The evoprompt runner's own --eval-pool drives a final eval too; we point
# it at val18 for selection (matches small-val pool). Stage 2 below is the
# canonical 70-instance test eval that lands in results.json for cross-
# baseline tables.
STAGE1_DIR="${RUN_DIR}/stage1_evolve"
mkdir -p "${STAGE1_DIR}/logs"
TB_TRAIN_POOL="train" \
TB_EVAL_POOL="${SMALL_VAL_POOL}" \
bal_run_python "${STAGE1_DIR}/logs/run.log" \
  python -u evoprompt_repro/run_evoprompt_benchmark.py \
    --benchmark terminal_bench \
    --pop-size "${POP_SIZE}" \
    --num-generations "${NUM_GENERATIONS}" \
    --fitness-k "${FITNESS_K}" \
    --val-episodes "${SMALL_VAL_EPISODES}" \
    --eval-pool "${EVOPROMPT_EVAL_POOL_ARG}" \
    --eval-episodes "${SMALL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --output-dir "${RUN_DIR}" \
    --run-name "stage1_evolve" \
    --seed "${SEED}"

BEST_PROMPT_FILE="${STAGE1_DIR}/best_prompt.txt"

# ─── Stage 2: final test eval on test70 (unified fewshots entrypoint) ────────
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

  bal_summary "EvoPrompt baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "EvoPrompt baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/results.json" \
    "${BEST_PROMPT_FILE}"
fi
