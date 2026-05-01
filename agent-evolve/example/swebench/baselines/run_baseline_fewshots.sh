#!/usr/bin/env bash
# run_baseline_fewshots.sh — Few-shots baseline on SWE-Bench (full pipeline).
#
# Pipeline:
#   1. Small-val sanity pass on the 15-instance pool (val_small15) — verifies
#      the few-shots file actually loads & runs end-to-end before the full val.
#   2. Final eval on the 35-instance test pool (val_test35).
# (Note: val_small15 + val_test35 = the original 50-instance val pool, split
# under seed 12345 into a 15/35 small/test partition.)
#
# Resume: the script always re-uses ${RUN_DIR}/episode_cache so re-running
# (or after a crash) skips already-completed (pool, ep, prompt) rollouts.
#
# Tunables (override via env):
#   RUN_NAME           default: fewshots_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   FEWSHOTS_FILE      default: fewshots_repro/fewshots/swebench.md
#   SMALL_VAL_POOL     default: val_small15  (15 instances)
#   SMALL_VAL_EPISODES default: 15
#   FINAL_VAL_POOL     default: val_test35   (35 instances)
#   FINAL_VAL_EPISODES default: 35
#   MAX_TURNS          default: 100
#   MAX_WORKERS        default: 15
#   SKIP_SMALL_VAL     default: 0  (1 to skip the sanity pass)
#   ALLOW_MISSING_IMAGES default: 0
#
# Estimated runtime (15 min/task, 15 workers):
#   small val (15 ep) → 1 batch * 15 min  ≈ 0.25 h
#   final val (35 ep) → 3 batches * 15 min ≈ 0.75 h
#   total                                    ≈ 1.0 h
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
register_baseline_cleanup

FEWSHOTS_FILE="${FEWSHOTS_FILE:-${REPO_ROOT}/fewshots_repro/fewshots/swebench.md}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val_small15}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-15}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-val_test35}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-35}"
MAX_TURNS="${MAX_TURNS:-100}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SKIP_SMALL_VAL="${SKIP_SMALL_VAL:-0}"
SEED="${SEED:-42}"

if [[ ! -f "${FEWSHOTS_FILE}" ]]; then
  echo "ERROR: fewshots file not found: ${FEWSHOTS_FILE}" >&2
  exit 1
fi

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  Few-shots baseline (SWE-Bench)"
bal_log "  Run dir       : ${RUN_DIR}"
bal_log "  Fewshots file : ${FEWSHOTS_FILE}"
bal_log "  Workers       : ${MAX_WORKERS}"
bal_log "  Small val pool: ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep)  [SKIP=${SKIP_SMALL_VAL}]"
bal_log "  Final val pool: ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)"
bal_log "  Max turns     : ${MAX_TURNS}"
bal_log "  LLM           : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
bal_log "════════════════════════════════════════════════════════════════════"

# Image preflight covers both pools (both come from the same val source).
preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "0"

# ─── Stage 1: small-val sanity pass ──────────────────────────────────────────
if [[ "${SKIP_SMALL_VAL}" != "1" ]]; then
  STAGE1_DIR="${RUN_DIR}/stage1_small_val"
  mkdir -p "${STAGE1_DIR}/logs"
  bal_run_python "${STAGE1_DIR}/logs/run.log" \
    python -u fewshots_repro/run_fewshots_benchmark.py \
      --benchmark swebench \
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
    --benchmark swebench \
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
