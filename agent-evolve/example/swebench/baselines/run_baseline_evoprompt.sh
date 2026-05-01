#!/usr/bin/env bash
# run_baseline_evoprompt.sh — EvoPrompt-DE baseline on SWE-Bench (full pipeline).
#
# Pipeline:
#   1. Initial population fitness on the train pool (pop * fitness_k rollouts,
#      each fitness call's K episodes run in parallel).
#   2. DE loop for num_generations generations (also per-fitness parallel).
#   3. Val selection: run each final-pop prompt on the small val pool
#      (val_small15, 15 ep, parallel). Best-on-small-val prompt wins.
#   4. Final eval on val_test35 (35 ep, parallel) via
#      fewshots_repro/run_fewshots_benchmark.py for unified results.json.
#
# Tunables (override via env):
#   RUN_NAME             default: evoprompt_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   POP_SIZE             default: 4
#   NUM_GENERATIONS      default: 4
#   FITNESS_K            default: 5      (5 train ep per fitness call)
#                                          total train rollouts = (1+T)*N*K = 100
#   SMALL_VAL_POOL       default: val_small15
#   SMALL_VAL_EPISODES   default: 15
#   FINAL_VAL_POOL       default: val_test35
#   FINAL_VAL_EPISODES   default: 35
#   MAX_TURNS            default: 100
#   MAX_WORKERS          default: 15
#   SEED                 default: 42
#   SKIP_FINAL_VAL       default: 0
#
# Estimated runtime (15 min/task, 15 workers):
#   train fitness  20 fitness units * 15 min                ≈ 5 h
#   val selection  4 prompts * 1 batch (15 ep) * 15 min     ≈ 1 h
#   final val      35 / 15 = 3 batches * 15 min             ≈ 0.75 h
#   total                                                   ≈ 6.75 h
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
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val_small15}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-15}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-val_test35}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-35}"
MAX_TURNS="${MAX_TURNS:-100}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

TRAIN_TOTAL=$(( (1 + NUM_GENERATIONS) * POP_SIZE * FITNESS_K ))
preflight_count=$(( TRAIN_TOTAL > 100 ? 100 : TRAIN_TOTAL ))

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  EvoPrompt-DE baseline (SWE-Bench)"
bal_log "  Run dir          : ${RUN_DIR}"
bal_log "  Pop / Gens / K   : ${POP_SIZE} / ${NUM_GENERATIONS} / ${FITNESS_K}"
bal_log "  Total train ep   : (1+T)*N*K = ${TRAIN_TOTAL}"
bal_log "  Small val pool   : ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep) per prompt"
bal_log "  Final val pool   : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)  [SKIP=${SKIP_FINAL_VAL}]"
bal_log "  Workers          : fitness=${MAX_WORKERS} val=${MAX_WORKERS} final=${MAX_WORKERS}"
bal_log "  Max turns        : ${MAX_TURNS}"
bal_log "  Seed             : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${LOCAL_DATA_DIR}/train_instances.jsonl" "${preflight_count}"
preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "0"

# ─── Stage 1: DE evolution + small-val selection ─────────────────────────────
# The evoprompt runner's own --eval-pool drives a final eval too; we point it
# at the small val (same as selection) since stage 2 below is the canonical
# 35-instance test eval that lands in results.json for cross-baseline tables.
STAGE1_DIR="${RUN_DIR}/stage1_evolve"
mkdir -p "${STAGE1_DIR}/logs"
SWEBENCH_TRAIN_POOL=train \
SWEBENCH_EVAL_POOL="${SMALL_VAL_POOL}" \
bal_run_python "${STAGE1_DIR}/logs/run.log" \
  python -u evoprompt_repro/run_evoprompt_benchmark.py \
    --benchmark swebench \
    --pop-size "${POP_SIZE}" \
    --num-generations "${NUM_GENERATIONS}" \
    --fitness-k "${FITNESS_K}" \
    --val-pool "${SMALL_VAL_POOL}" \
    --val-episodes "${SMALL_VAL_EPISODES}" \
    --eval-pool "${SMALL_VAL_POOL}" \
    --eval-episodes "${SMALL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --fitness-max-workers "${MAX_WORKERS}" \
    --val-max-workers "${MAX_WORKERS}" \
    --final-eval-max-workers "${MAX_WORKERS}" \
    --output-dir "${RUN_DIR}" \
    --run-name "stage1_evolve" \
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
      --benchmark swebench \
      --pool "${FINAL_VAL_POOL}" \
      --eval-episodes "${FINAL_VAL_EPISODES}" \
      --max-turns "${MAX_TURNS}" \
      --max-workers "${MAX_WORKERS}" \
      --fewshots-file "${BEST_PROMPT_FILE}" \
      --output-dir "${RUN_DIR}" \
      --run-name "stage2_final_val" \
      --cache-dir "${RUN_DIR}/episode_cache" \
      --seed "${SEED}"

  bal_summary "EvoPrompt baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "EvoPrompt baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/results.json" \
    "${BEST_PROMPT_FILE}"
fi
