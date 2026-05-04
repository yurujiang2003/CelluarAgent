#!/usr/bin/env bash
# run_baseline_fewshots.sh — Few-shots baseline on IFBench (full pipeline).
#
# Pipeline:
#   1. Small-val sanity pass on the 50-prompt val pool
#      (ifbench_val.jsonl) — verifies the few-shots file actually loads
#      and that the verifier produces a sensible score before the
#      final test pass. Mirrors the SWE-Bench convention where val is
#      the selection / probation set.
#   2. Final eval on the 100-prompt test pool (ifbench_test.jsonl) —
#      the held-out number we report for the chosen best-on-val
#      checkpoint, matching the SWE-Bench baseline pipeline.
#
# Resume: ${RUN_DIR}/episode_cache is the canonical resume mechanism.
# Re-running the script picks up at the next un-cached
# (pool, ep, prompt+max_turns) triple — works the same way as in the
# SWE-Bench baselines because it's the same shared adapter.
#
# Tunables (override via env):
#   RUN_NAME             default: fewshots_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs_ifbench
#   FEWSHOTS_FILE        default: fewshots_repro/fewshots/ifbench.md
#   SMALL_VAL_POOL       default: val   (50 prompts)
#   SMALL_VAL_EPISODES   default: 50
#   FINAL_VAL_POOL       default: test  (100 prompts)
#   FINAL_VAL_EPISODES   default: 100
#   MAX_TURNS            default: 12
#   MAX_WORKERS          default: 15
#   SKIP_SMALL_VAL       default: 0  (1 to skip the sanity pass)
#   SEED                 default: 42
#
# Estimated runtime (~30 s/task, 15 workers — verifier is local Python):
#   small val  (50) → 4 batches * 30s        ≈ 2 min
#   final test (100) → 7 batches * 30s       ≈ 3.5 min
#   total LLM-bound (most cost is in API)    ≈ 6 min for fast model
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="fewshots"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
RUN_NAME="$(sanitize_run_name "${RUN_NAME}")"
OUTPUT_DIR="${OUTPUT_DIR:-${BASELINE_OUTPUT_ROOT}/${BASELINE_NAME}}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"
BAL_RUN_LOG="${RUN_DIR}/logs/launcher.log"

FEWSHOTS_FILE="${FEWSHOTS_FILE:-${REPO_ROOT}/fewshots_repro/fewshots/ifbench.md}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-50}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-100}"
MAX_TURNS="${MAX_TURNS:-12}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SKIP_SMALL_VAL="${SKIP_SMALL_VAL:-0}"
SEED="${SEED:-42}"

if [[ ! -f "${FEWSHOTS_FILE}" ]]; then
  echo "ERROR: fewshots file not found: ${FEWSHOTS_FILE}" >&2
  exit 1
fi

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  Few-shots baseline (IFBench)"
bal_log "  Run dir       : ${RUN_DIR}"
bal_log "  Fewshots file : ${FEWSHOTS_FILE}"
bal_log "  Workers       : ${MAX_WORKERS}"
bal_log "  Small val pool: ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep)  [SKIP=${SKIP_SMALL_VAL}]"
bal_log "  Final val pool: ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)"
bal_log "  Max turns     : ${MAX_TURNS}"
bal_log "  LLM           : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
bal_log "════════════════════════════════════════════════════════════════════"
bal_resume_hint

# ─── Stage 1: small-val sanity pass ──────────────────────────────────────────
if [[ "${SKIP_SMALL_VAL}" != "1" ]]; then
  STAGE1_DIR="${RUN_DIR}/stage1_small_val"
  mkdir -p "${STAGE1_DIR}/logs"
  bal_run_python "${STAGE1_DIR}/logs/run.log" \
    python -u fewshots_repro/run_fewshots_benchmark.py \
      --benchmark ifbench \
      --pool "${SMALL_VAL_POOL}" \
      --eval-episodes "${SMALL_VAL_EPISODES}" \
      --max-turns "${MAX_TURNS}" \
      --max-workers "${MAX_WORKERS}" \
      --fewshots-file "${FEWSHOTS_FILE}" \
      --output-dir "${RUN_DIR}" \
      --run-name "stage1_small_val" \
      --cache-dir "${RUN_DIR}/episode_cache" \
      --seed "${SEED}"
fi

# ─── Stage 2: final test eval ────────────────────────────────────────────────
STAGE2_DIR="${RUN_DIR}/stage2_final_val"
mkdir -p "${STAGE2_DIR}/logs"
bal_run_python "${STAGE2_DIR}/logs/run.log" \
  python -u fewshots_repro/run_fewshots_benchmark.py \
    --benchmark ifbench \
    --pool "${FINAL_VAL_POOL}" \
    --eval-episodes "${FINAL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --max-workers "${MAX_WORKERS}" \
    --fewshots-file "${FEWSHOTS_FILE}" \
    --output-dir "${RUN_DIR}" \
    --run-name "stage2_final_val" \
    --cache-dir "${RUN_DIR}/episode_cache" \
    --seed "${SEED}"

bal_summary "Few-shots baseline finished" \
  "${STAGE2_DIR}/results.json" \
  "${FEWSHOTS_FILE}"
