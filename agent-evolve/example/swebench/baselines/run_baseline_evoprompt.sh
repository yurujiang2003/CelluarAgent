#!/usr/bin/env bash
# run_baseline_evoprompt.sh — EvoPrompt-DE baseline on SWE-Bench (full pipeline).
#
# Pipeline:
#   1. Initial population fitness on the train pool (pop * fitness_k rollouts,
#      each fitness call's K episodes run in parallel).
#   2. DE loop for num_generations generations (also per-fitness parallel).
#   3. Val selection: run each final-pop prompt on val_mini (10 ep, parallel).
#      Best-on-val_mini prompt wins.
#   4. Final eval on full SWE-Bench val pool (50 ep, parallel) using
#      fewshots_repro/run_fewshots_benchmark.py for unified results.json.
#
# Tunables (override via env):
#   RUN_NAME            default: evoprompt_${MODEL_SLUG}_${TIMESTAMP}
#   POP_SIZE            default: 4
#   NUM_GENERATIONS     default: 4
#   FITNESS_K           default: 5      (5 train ep per fitness call)
#                                         total train rollouts = (1+T)*N*K = 100
#   VAL_MINI_EPISODES   default: 10     (val_mini for prompt selection)
#   FINAL_VAL_EPISODES  default: 50
#   MAX_TURNS           default: 100
#   MAX_WORKERS         default: 10
#   SEED                default: 42
#   SKIP_FINAL_VAL      default: 0
#
# Estimated runtime (15 min/task, 10 workers):
#   train fitness  20 fitness units * 15 min ≈ 5 h
#   val selection  4 prompts * 15 min        ≈ 1 h
#   final val      5 batches * 15 min        ≈ 1.25 h
#   total                                    ≈ 7.25 h
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="evoprompt"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/evoprompt_runs}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"

POP_SIZE="${POP_SIZE:-4}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
FITNESS_K="${FITNESS_K:-5}"
VAL_MINI_EPISODES="${VAL_MINI_EPISODES:-10}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-50}"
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
bal_log "  Val_mini ep/prompt: ${VAL_MINI_EPISODES}"
bal_log "  Final val ep     : ${FINAL_VAL_EPISODES}    (SKIP_FINAL_VAL=${SKIP_FINAL_VAL})"
bal_log "  Workers          : fitness=${MAX_WORKERS}, val=${MAX_WORKERS}, final=${MAX_WORKERS}"
bal_log "  Max turns        : ${MAX_TURNS}"
bal_log "  Seed             : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${LOCAL_DATA_DIR}/train_instances.jsonl" "${preflight_count}"
preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "${FINAL_VAL_EPISODES}"

# ─── Stage 1: DE evolution + val selection ───────────────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_evolve"
mkdir -p "${STAGE1_DIR}/logs"
bal_log "Stage 1: DE population evolution + val_mini selection"
# evoprompt's --eval-pool drives the FINAL eval inside the runner; we'd rather
# do that with the unified fewshots entrypoint in stage 2. So we point its
# internal final eval at val_mini too (cheap) and use stage 2 for the real
# 50-instance number.
SWEBENCH_TRAIN_POOL=train \
SWEBENCH_EVAL_POOL=val_mini \
python -u evoprompt_repro/run_evoprompt_benchmark.py \
  --benchmark swebench \
  --pop-size "${POP_SIZE}" \
  --num-generations "${NUM_GENERATIONS}" \
  --fitness-k "${FITNESS_K}" \
  --val-pool val_mini \
  --val-episodes "${VAL_MINI_EPISODES}" \
  --eval-pool val_mini \
  --eval-episodes "${VAL_MINI_EPISODES}" \
  --max-turns "${MAX_TURNS}" \
  --fitness-max-workers "${MAX_WORKERS}" \
  --val-max-workers "${MAX_WORKERS}" \
  --final-eval-max-workers "${MAX_WORKERS}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-name "${RUN_NAME}/stage1_evolve" \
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
  bal_log "Stage 2: final val on full val pool (${FINAL_VAL_EPISODES} ep)"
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

  bal_summary "EvoPrompt baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "EvoPrompt baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/results.json" \
    "${BEST_PROMPT_FILE}"
fi
