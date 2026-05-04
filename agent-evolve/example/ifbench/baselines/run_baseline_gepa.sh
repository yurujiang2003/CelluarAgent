#!/usr/bin/env bash
# run_baseline_gepa.sh — GEPA baseline on IFBench (full pipeline).
#
# IFBench's verifier is local Python so the GEPA optimizer core can be
# parallelised more aggressively than on SWE-Bench (no Docker
# singleton). We still keep ``--max-workers 1`` for the GEPA core
# because GEPA's reflection loop is sequential by design; the external
# evaluations (baseline / optimised / final test) run in parallel via
# ``--external-eval-max-workers``.
#
# Pipeline:
#   1. GEPA train + on-the-fly val (50 prompts) selection — this is
#      the "verify" pool that gates which mutated prompts win.
#   2. GEPA-internal final eval on val for baseline + optimised.
#   3. Final eval on test (100 prompts) via fewshots_repro for unified
#      results.json schema. This is the held-out number we report for
#      the chosen best-on-val prompt, matching the SWE-Bench
#      baseline's val/test split discipline.
#
# Tunables (override via env):
#   RUN_NAME             default: gepa_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs_ifbench
#   TRAIN_EPISODES       default: 100   (no halving needed — verifier is local)
#   MAX_METRIC_CALLS     default: 80
#   REFLECTION_LM        default: openai/gpt-5
#   REFLECTION_MINIBATCH default: 5
#   SMALL_VAL_POOL       default: val   (50 prompts)
#   SMALL_VAL_EPISODES   default: 50
#   FINAL_VAL_POOL       default: test  (100 prompts)
#   FINAL_VAL_EPISODES   default: 100
#   MAX_TURNS            default: 12
#   MAX_WORKERS          default: 15  (used only for external evals)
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

TRAIN_EPISODES="${TRAIN_EPISODES:-100}"
MAX_METRIC_CALLS="${MAX_METRIC_CALLS:-80}"
REFLECTION_LM="${REFLECTION_LM:-openai/gpt-5}"
REFLECTION_MINIBATCH="${REFLECTION_MINIBATCH:-5}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-50}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-100}"
MAX_TURNS="${MAX_TURNS:-12}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SEED="${SEED:-42}"
SKIP_FINAL_VAL="${SKIP_FINAL_VAL:-0}"

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  GEPA baseline (IFBench, full-train policy)"
bal_log "  Run dir             : ${RUN_DIR}"
bal_log "  Train episodes      : ${TRAIN_EPISODES}"
bal_log "  Max metric calls    : ${MAX_METRIC_CALLS}"
bal_log "  Reflection LM       : ${REFLECTION_LM}"
bal_log "  Reflection minibatch: ${REFLECTION_MINIBATCH}"
bal_log "  Small val pool      : ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep)"
bal_log "  Final val pool      : ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)  [SKIP=${SKIP_FINAL_VAL}]"
bal_log "  External workers    : ${MAX_WORKERS}    (GEPA core: 1)"
bal_log "  Max turns           : ${MAX_TURNS}"
bal_log "  Seed                : ${SEED}"
bal_log "════════════════════════════════════════════════════════════════════"
bal_resume_hint

# ─── Stage 1: GEPA training ──────────────────────────────────────────────────
STAGE1_DIR="${RUN_DIR}/stage1_gepa"
mkdir -p "${STAGE1_DIR}/logs"
bal_run_python "${STAGE1_DIR}/logs/run.log" \
  python -u gepa_repro/run_gepa_benchmark.py \
    --benchmark ifbench \
    --train-episodes "${TRAIN_EPISODES}" \
    --eval-episodes "${SMALL_VAL_EPISODES}" \
    --max-metric-calls "${MAX_METRIC_CALLS}" \
    --reflection-lm "${REFLECTION_LM}" \
    --reflection-minibatch-size "${REFLECTION_MINIBATCH}" \
    --max-workers 1 \
    --external-eval-max-workers "${MAX_WORKERS}" \
    --max-turns "${MAX_TURNS}" \
    --run-dir "${RUN_DIR}" \
    --run-name "stage1_gepa" \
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

  bal_summary "GEPA baseline finished (incl. final val)" \
    "${RUN_DIR}/stage2_final_val/results.json" \
    "${BEST_PROMPT_FILE}"
else
  bal_summary "GEPA baseline stage 1 finished (final val skipped)" \
    "${STAGE1_DIR}/summary.json" \
    "${BEST_PROMPT_FILE}"
fi
