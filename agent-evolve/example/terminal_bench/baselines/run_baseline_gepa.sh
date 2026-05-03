#!/usr/bin/env bash
# run_baseline_gepa.sh — GEPA baseline on Terminal-Bench (full pipeline,
# cross-distribution: train on TB-1, select on TB-2 val18, report on TB-2 test70).
#
# Note on parallelism: GEPA's optimizer core is serial (in-process executor
# that cannot be safely run with multiple workers when the env is a process
# singleton). Each TB rollout is independent of GEPA's metric-call sequence
# though, so the TB env can typically be parallelised; we still default
# --max-workers=1 inside the GEPA core to match upstream policy and avoid
# subtle races. Wrapper-level external evaluations (final test on test70)
# parallelise via fewshots_repro/run_fewshots_benchmark.py.
#
# Pipeline:
#   1. GEPA train on TB-1 + on-the-fly small-val (val18) selection.
#   2. Final eval on test70 via fewshots_repro for unified results.json.
#
# Tunables (override via env):
#   RUN_NAME             default: gepa_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   TRAIN_EPISODES       default: 8       (small TB-1 budget; override per study)
#   MAX_METRIC_CALLS     default: 48      (GEPA core budget; matches upstream default)
#   REFLECTION_LM        default: openrouter-direct
#   REFLECTION_MINIBATCH default: 2
#   SMALL_VAL_POOL       default: val18
#   SMALL_VAL_EPISODES   default: 18
#   FINAL_VAL_POOL       default: test70
#   FINAL_VAL_EPISODES   default: 70
#   MAX_TURNS            default: 50      (TB project default)
#   MAX_WORKERS          default: 15      (used only for external evals)
#   SEED                 default: 42
#   SKIP_FINAL_VAL       default: 0
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="gepa"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
RUN_NAME="$(sanitize_run_name "${RUN_NAME}")"
OUTPUT_DIR="${OUTPUT_DIR:-${BASELINE_OUTPUT_ROOT}/${BASELINE_NAME}}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"
BAL_RUN_LOG="${RUN_DIR}/logs/launcher.log"
register_baseline_cleanup

TRAIN_EPISODES="${TRAIN_EPISODES:-8}"
MAX_METRIC_CALLS="${MAX_METRIC_CALLS:-48}"
REFLECTION_LM="${REFLECTION_LM:-openrouter-direct}"
REFLECTION_MINIBATCH="${REFLECTION_MINIBATCH:-2}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val18}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-18}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test70}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-70}"
MAX_TURNS="${MAX_TURNS:-50}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  GEPA baseline (Terminal-Bench, TB-1 train → TB-2 holdout)"
bal_log "  Run dir             : ${RUN_DIR}"
bal_log "  Train episodes      : ${TRAIN_EPISODES} (first N of TB-1 train pool)"
bal_log "  Max metric calls    : ${MAX_METRIC_CALLS}"
bal_log "  Reflection LM       : ${REFLECTION_LM}"
bal_log "  Reflection minibatch: ${REFLECTION_MINIBATCH}"
bal_log "  Small val pool      : ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep)"
bal_log "  Final val pool      : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)  [SKIP=${SKIP_FINAL_VAL}]"
bal_log "  GEPA core workers   : 1 (forced — local runner --max-workers; serial policy)"
bal_log "  Final eval workers  : runner-controlled (fewshots CLI has no --max-workers)"
bal_log "  Max turns           : ${MAX_TURNS}"
bal_log "  Seed                : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"

preflight_docker_images "${TB1_DATA_DIR}/train_instances.jsonl" "${TRAIN_EPISODES}"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/val_instances.jsonl" "0"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/test_instances.jsonl" "0"

# ─── Stage 1: GEPA training + intra-step val on val18 ────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_gepa"
mkdir -p "${STAGE1_DIR}/logs"
TB_TRAIN_POOL="train" \
TB_EVAL_POOL="${SMALL_VAL_POOL}" \
bal_run_python "${STAGE1_DIR}/logs/run.log" \
  python -u gepa_repro/run_gepa_benchmark.py \
    --benchmark terminal_bench \
    --train-episodes "${TRAIN_EPISODES}" \
    --validation-episodes "${SMALL_VAL_EPISODES}" \
    --eval-episodes "${SMALL_VAL_EPISODES}" \
    --max-metric-calls "${MAX_METRIC_CALLS}" \
    --reflection-lm "${REFLECTION_LM}" \
    --reflection-minibatch-size "${REFLECTION_MINIBATCH}" \
    --max-workers 1 \
    --max-turns "${MAX_TURNS}" \
    --run-dir "${RUN_DIR}" \
    --run-name "stage1_gepa" \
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

  bal_summary "GEPA baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "GEPA baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/summary.json" \
    "${BEST_PROMPT_FILE}"
fi
