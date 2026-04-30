#!/usr/bin/env bash
# run_baseline_gepa.sh — GEPA baseline on SWE-Bench (full pipeline).
#
# IMPORTANT: GEPA's optimizer core uses an in-process executor that cannot
# be safely run with multiple workers on SWE-Bench (the SWEBenchEnvironment
# is a process singleton). The wrapper therefore forces the GEPA core to
# max_workers=1. Train pool is **halved to 50** to keep total runtime under
# 24 h with this constraint, per the >24h halving policy.
#
# Wrapper-level evaluations (baseline_eval, optimized_eval, test_runs)
# parallelise over independent episodes via ProcessPoolExecutor at
# --external-eval-max-workers (default 10).
#
# Pipeline:
#   1. GEPA train + on-the-fly val_mini selection
#   2. GEPA-internal final eval on val_mini for both baseline + optimized
#   3. Final eval on full SWE-Bench val pool (50) using fewshots_repro
#      runner for unified results.json schema.
#
# Tunables (override via env):
#   RUN_NAME            default: gepa_${MODEL_SLUG}_${TIMESTAMP}
#   TRAIN_EPISODES      default: 50    (halved from 100 due to GEPA serial core)
#   MAX_METRIC_CALLS    default: 80
#   REFLECTION_LM       default: openai/gpt-5
#   REFLECTION_MINIBATCH default: 5
#   VAL_MINI_EPISODES   default: 10
#   FINAL_VAL_EPISODES  default: 50
#   MAX_TURNS           default: 100
#   MAX_WORKERS         default: 10  (used only for external evals)
#   SEED                default: 42
#   SKIP_FINAL_VAL      default: 0
#
# Estimated runtime (15 min/task, 10 workers external; GEPA core serial):
#   GEPA core      80 metric calls * 15 min ≈ 20 h
#   external evals (baseline+optimized val_mini, ~20 ep) ≈ 0.5 h
#   final val (50 ep)                                    ≈ 1.25 h
#   total                                                ≈ 22 h
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="gepa"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/gepa_runs}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"

TRAIN_EPISODES="${TRAIN_EPISODES:-50}"
MAX_METRIC_CALLS="${MAX_METRIC_CALLS:-80}"
REFLECTION_LM="${REFLECTION_LM:-openai/gpt-5}"
REFLECTION_MINIBATCH="${REFLECTION_MINIBATCH:-5}"
VAL_MINI_EPISODES="${VAL_MINI_EPISODES:-10}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-50}"
MAX_TURNS="${MAX_TURNS:-100}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  GEPA baseline (SWE-Bench, halved-train policy)"
bal_log "  Run dir            : ${RUN_DIR}"
bal_log "  Train episodes     : ${TRAIN_EPISODES} (halved: GEPA core is serial on SWE-Bench)"
bal_log "  Max metric calls   : ${MAX_METRIC_CALLS}"
bal_log "  Reflection LM      : ${REFLECTION_LM}"
bal_log "  Reflection minibatch: ${REFLECTION_MINIBATCH}"
bal_log "  Val_mini ep        : ${VAL_MINI_EPISODES}"
bal_log "  Final val ep       : ${FINAL_VAL_EPISODES}    (SKIP_FINAL_VAL=${SKIP_FINAL_VAL})"
bal_log "  External workers   : ${MAX_WORKERS}    (GEPA core: 1)"
bal_log "  Max turns          : ${MAX_TURNS}"
bal_log "  Seed               : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${LOCAL_DATA_DIR}/train_instances.jsonl" "${TRAIN_EPISODES}"
preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "${FINAL_VAL_EPISODES}"

# ─── Stage 1: GEPA training ──────────────────────────────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_gepa"
mkdir -p "${STAGE1_DIR}/logs"
bal_log "Stage 1: GEPA optimization (core serial, external evals parallel)"
SWEBENCH_TRAIN_POOL=train \
SWEBENCH_EVAL_POOL=val_mini \
python -u gepa_repro/run_gepa_benchmark.py \
  --benchmark swebench \
  --train-episodes "${TRAIN_EPISODES}" \
  --eval-episodes "${VAL_MINI_EPISODES}" \
  --max-metric-calls "${MAX_METRIC_CALLS}" \
  --reflection-lm "${REFLECTION_LM}" \
  --reflection-minibatch-size "${REFLECTION_MINIBATCH}" \
  --max-workers 1 \
  --external-eval-max-workers "${MAX_WORKERS}" \
  --max-turns "${MAX_TURNS}" \
  --run-dir "${OUTPUT_DIR}" \
  --run-name "${RUN_NAME}/stage1_gepa" \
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

  bal_summary "GEPA baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "GEPA baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/summary.json" \
    "${BEST_PROMPT_FILE}"
fi
