#!/usr/bin/env bash
# run_baseline_fewshots.sh — Few-shots baseline on Terminal-Bench
# (cross-distribution: demos from TB-1 train, eval on TB-2 held-out).
#
# Pipeline:
#   1. Small-val sanity pass on val18 (18 OOD instances) — verifies the
#      few-shots file actually loads & runs end-to-end before the full test.
#   2. Final eval on test70 (70 OOD instances) — paper-grade reported number.
# (val18 + test70 = 88-task TB-2 holdout, partitioned under the locked
# seed=12345 / val_frac=0.2 protocol; same protocol all baselines share.)
#
# Resume: ${RUN_DIR}/episode_cache is the canonical resume mechanism; the
# fewshots runner consults it (when supported) to skip already-completed
# (pool, ep, prompt) rollouts. If the underlying runner does not yet honor
# `--cache-dir`, the directory is still created so consecutive baselines
# can share it.
#
# Tunables (override via env):
#   RUN_NAME             default: fewshots_${MODEL_SLUG}_${TIMESTAMP}
#   BASELINE_OUTPUT_ROOT default: ${REPO_ROOT}/baseline_runs
#   FEWSHOTS_FILE        default: fewshots_repro/fewshots/terminal_bench.md
#   SMALL_VAL_POOL       default: val18  (18 instances)
#   SMALL_VAL_EPISODES   default: 18
#   FINAL_VAL_POOL       default: test70 (70 instances)
#   FINAL_VAL_EPISODES   default: 70
#   MAX_TURNS            default: 50  (TB project default)
#   MAX_WORKERS          default: 15
#   SKIP_SMALL_VAL       default: 0
#   ALLOW_MISSING_IMAGES default: 1   (TB builds images on demand)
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

FEWSHOTS_FILE="${FEWSHOTS_FILE:-${REPO_ROOT}/fewshots_repro/fewshots/terminal_bench.md}"
SMALL_VAL_POOL="${SMALL_VAL_POOL:-val18}"
SMALL_VAL_EPISODES="${SMALL_VAL_EPISODES:-18}"
FINAL_VAL_POOL="${FINAL_VAL_POOL:-test70}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-70}"
MAX_TURNS="${MAX_TURNS:-50}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SKIP_SMALL_VAL="${SKIP_SMALL_VAL:-0}"
SEED="${SEED:-42}"

if [[ ! -f "${FEWSHOTS_FILE}" ]]; then
  echo "ERROR: fewshots file not found: ${FEWSHOTS_FILE}" >&2
  exit 1
fi
if grep -q "__FILL_ME_IN__" "${FEWSHOTS_FILE}" 2>/dev/null; then
  echo "ERROR: ${FEWSHOTS_FILE} still contains __FILL_ME_IN__ sentinel." >&2
  echo "Fill in real worked examples before running." >&2
  exit 1
fi

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  Few-shots baseline (Terminal-Bench, TB-1 demos → TB-2 holdout)"
bal_log "  Run dir       : ${RUN_DIR}"
bal_log "  Fewshots file : ${FEWSHOTS_FILE}"
bal_log "  Workers       : (runner-controlled; --max-workers not in fewshots CLI)"
bal_log "  Small val pool: ${SMALL_VAL_POOL} (${SMALL_VAL_EPISODES} ep)  [SKIP=${SKIP_SMALL_VAL}]"
bal_log "  Final val pool: ${FINAL_VAL_POOL} (${FINAL_VAL_EPISODES} ep)"
bal_log "  Max turns     : ${MAX_TURNS}"
bal_log "  LLM           : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
bal_log "════════════════════════════════════════════════════════════════════"

# Image preflight covers both held-out pools (TB builds on demand, so this
# is mostly a sanity ping — most images will not exist locally and that's OK).
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/val_instances.jsonl" "0"
preflight_docker_images "${TB2_EVAL_SPLIT_DIR}/test_instances.jsonl" "0"

# ─── Stage 1: small-val sanity pass on val18 ────────────────────────────────
if [[ "${SKIP_SMALL_VAL}" != "1" ]]; then
  STAGE1_DIR="${RUN_DIR}/stage1_small_val"
  mkdir -p "${STAGE1_DIR}/logs"
  bal_run_python "${STAGE1_DIR}/logs/run.log" \
    python -u fewshots_repro/run_fewshots_benchmark.py \
      --benchmark terminal_bench \
      --pool "${SMALL_VAL_POOL}" \
      --eval-episodes "${SMALL_VAL_EPISODES}" \
      --max-turns "${MAX_TURNS}" \
      --fewshots-file "${FEWSHOTS_FILE}" \
      --output-dir "${RUN_DIR}" \
      --run-name "stage1_small_val" \
      --seed "${SEED}"
fi

# ─── Stage 2: final test eval on test70 ──────────────────────────────────────
STAGE2_DIR="${RUN_DIR}/stage2_final_val"
mkdir -p "${STAGE2_DIR}/logs"
bal_run_python "${STAGE2_DIR}/logs/run.log" \
  python -u fewshots_repro/run_fewshots_benchmark.py \
    --benchmark terminal_bench \
    --pool "${FINAL_VAL_POOL}" \
    --eval-episodes "${FINAL_VAL_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --fewshots-file "${FEWSHOTS_FILE}" \
    --output-dir "${RUN_DIR}" \
    --run-name "stage2_final_val" \
    --seed "${SEED}"

bal_summary "Few-shots baseline finished" \
  "${STAGE2_DIR}/results.json" \
  "${FEWSHOTS_FILE}"
