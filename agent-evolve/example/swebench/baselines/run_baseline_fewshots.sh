#!/usr/bin/env bash
# run_baseline_fewshots.sh — Few-shots baseline on SWE-Bench (full pipeline).
#
# Pipeline:
#   1. Optional small-val sanity pass on val_mini (10 instances) — validates
#      the few-shots file actually loads & runs end-to-end before committing
#      to the full val.
#   2. Final eval on the full SWE-Bench val pool (50 instances).
#
# Resume: the script always re-uses ${RUN_DIR}/episode_cache so re-running
# (or after a crash) skips already-completed (pool, ep, prompt) rollouts.
#
# Tunables (override via env):
#   RUN_NAME          default: fewshots_${MODEL_SLUG}_${TIMESTAMP}
#   FEWSHOTS_FILE     default: fewshots_repro/fewshots/swebench.md
#   VAL_MINI_EPISODES default: 10
#   FINAL_VAL_EPISODES default: 50
#   MAX_TURNS         default: 100
#   MAX_WORKERS       default: 10  (process pool over independent episodes)
#   SKIP_SMALL_VAL    default: 0 (set 1 to skip the val_mini sanity pass)
#   ALLOW_MISSING_IMAGES default: 0
#
# Estimated runtime (15 min/task, 10 workers):
#   small val (10 ep)  →  1 batch × 15 min ≈  0.25 h
#   final val (50 ep)  →  5 batches × 15 min ≈  1.25 h
#   total              ≈  1.5 h
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

BASELINE_NAME="fewshots"
RUN_NAME="${RUN_NAME:-${BASELINE_NAME}_${_MODEL_SLUG}_${RUN_TIMESTAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/fewshots_runs}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
mkdir -p "${RUN_DIR}/logs"

FEWSHOTS_FILE="${FEWSHOTS_FILE:-${REPO_ROOT}/fewshots_repro/fewshots/swebench.md}"
VAL_MINI_EPISODES="${VAL_MINI_EPISODES:-10}"
FINAL_VAL_EPISODES="${FINAL_VAL_EPISODES:-50}"
MAX_TURNS="${MAX_TURNS:-100}"
MAX_WORKERS="${MAX_WORKERS:-${BAL_MAX_WORKERS}}"
SKIP_SMALL_VAL="${SKIP_SMALL_VAL:-0}"

if [[ ! -f "${FEWSHOTS_FILE}" ]]; then
  echo "ERROR: fewshots file not found: ${FEWSHOTS_FILE}" >&2
  exit 1
fi

bal_log "════════════════════════════════════════════════════════════════════"
bal_log "  Few-shots baseline (SWE-Bench)"
bal_log "  Run dir     : ${RUN_DIR}"
bal_log "  Fewshots    : ${FEWSHOTS_FILE}"
bal_log "  Workers     : ${MAX_WORKERS}"
bal_log "  Val_mini ep : ${VAL_MINI_EPISODES}    (SKIP_SMALL_VAL=${SKIP_SMALL_VAL})"
bal_log "  Final val ep: ${FINAL_VAL_EPISODES}"
bal_log "  Max turns   : ${MAX_TURNS}"
bal_log "  LLM         : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
bal_log "════════════════════════════════════════════════════════════════════"

# Pre-pull image check (the val pool covers both val_mini and final val).
preflight_docker_images "${LOCAL_DATA_DIR}/val_instances.jsonl" "${FINAL_VAL_EPISODES}"

# ─── Stage 1: small-val sanity pass on val_mini ──────────────────────────────
if [[ "${SKIP_SMALL_VAL}" != "1" ]]; then
  STAGE1_DIR="${RUN_DIR}/stage1_val_mini"
  mkdir -p "${STAGE1_DIR}/logs"
  bal_log "Stage 1: small val (val_mini, ${VAL_MINI_EPISODES} ep, workers=${MAX_WORKERS})"
  SWEBENCH_EVAL_POOL=val_mini \
  python -u fewshots_repro/run_fewshots_benchmark.py \
    --benchmark swebench \
    --pool eval \
    --eval-episodes "${VAL_MINI_EPISODES}" \
    --max-turns "${MAX_TURNS}" \
    --max-workers "${MAX_WORKERS}" \
    --fewshots-file "${FEWSHOTS_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${RUN_NAME}/stage1_val_mini" \
    --cache-dir "${RUN_DIR}/episode_cache" \
    --seed "${SEED:-42}" \
    2>&1 | tee -a "${STAGE1_DIR}/logs/run.log"
fi

# ─── Stage 2: final val (full 50) ────────────────────────────────────────────
STAGE2_DIR="${RUN_DIR}/stage2_final_val"
mkdir -p "${STAGE2_DIR}/logs"
bal_log "Stage 2: final val (val, ${FINAL_VAL_EPISODES} ep, workers=${MAX_WORKERS})"
SWEBENCH_EVAL_POOL=val \
python -u fewshots_repro/run_fewshots_benchmark.py \
  --benchmark swebench \
  --pool eval \
  --eval-episodes "${FINAL_VAL_EPISODES}" \
  --max-turns "${MAX_TURNS}" \
  --max-workers "${MAX_WORKERS}" \
  --fewshots-file "${FEWSHOTS_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-name "${RUN_NAME}/stage2_final_val" \
  --cache-dir "${RUN_DIR}/episode_cache" \
  --seed "${SEED:-42}" \
  2>&1 | tee -a "${STAGE2_DIR}/logs/run.log"

bal_summary "Few-shots baseline finished" \
  "${STAGE2_DIR}/results.json" \
  "${FEWSHOTS_FILE}"
