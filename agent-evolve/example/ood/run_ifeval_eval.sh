#!/usr/bin/env bash
# example/ood/run_ifeval_eval.sh — Two-stage OOD evaluation on IFEval.
#
# Stage 1: static model (no skills loaded) on ifeval_test (100 prompts)
# Stage 2: same eval with a specified skill checkpoint loaded
#
# Both stages run by default and write per-stage summaries under
# ``monitor/raw_logs/<RUN_GROUP>__<stage>/`` plus a combined
# ``ood_eval_summary.{json,csv}`` under ``monitor/raw_logs/<RUN_GROUP>/``.
#
# IFEval is a deterministic verifier (vendored under
# ``environment/tasks/ifeval/ifeval_lib/``); no LLM judge is needed and
# the verifier itself does ZERO extra network calls beyond the agent
# model's own LLM traffic.
#
# Usage examples:
#
#   # Default: run BOTH stages with the IFBench checkpoint at the
#   # path below, parallel=100, on the 100-prompt seed=12345 test set.
#   CHECKPOINT_DIR=monitor/raw_logs/ifbench_glm_all/skill_files/0100_after_cycle_100 \
#     bash example/ood/run_ifeval_eval.sh
#
#   # Static-only (skip the skill checkpoint stage):
#   RUN_CHECKPOINT=0 \
#     bash example/ood/run_ifeval_eval.sh
#
#   # Checkpoint-only (skip the static model stage):
#   RUN_STATIC=0 CHECKPOINT_DIR=… \
#     bash example/ood/run_ifeval_eval.sh
#
#   # Custom test pool, e.g. the full 541-prompt upstream pool:
#   EVAL_DATASET_FILE=ifeval_full.jsonl CHECKPOINT_DIR=… \
#     bash example/ood/run_ifeval_eval.sh
#
#   DRY_RUN=1 CHECKPOINT_DIR=… bash example/ood/run_ifeval_eval.sh

set -euo pipefail
cd "$(dirname "$0")/../.."
source "example/ood/_common.sh"

# ─── Dataset selection ────────────────────────────────────────────────────────
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-environment/tasks/ifeval/dataset}"
EVAL_DATASET_FILE="${EVAL_DATASET_FILE:-ifeval_test.jsonl}"
EVAL_FILE="${LOCAL_DATA_DIR}/${EVAL_DATASET_FILE}"

if [[ ! -f "$EVAL_FILE" ]]; then
  echo "ERROR: evaluation dataset not found: $EVAL_FILE" >&2
  echo "Run: python environment/tasks/ifeval/scripts/prepare_ifeval_dataset.py" >&2
  echo "Available files under ${LOCAL_DATA_DIR}:" >&2
  ls -1 "${LOCAL_DATA_DIR}"/*.jsonl 2>/dev/null | sed 's,^,  ,' >&2 || true
  exit 1
fi

export IFEVAL_LOCAL_DATASET="${IFEVAL_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"
# Derive the ``split`` name from the filename: ifeval_test.jsonl → test.
_BASENAME="$(basename "$EVAL_DATASET_FILE")"
case "$_BASENAME" in
  ifeval_*.jsonl)
    _STEM="${_BASENAME#ifeval_}"
    IFEVAL_EVAL_SPLIT="${_STEM%.jsonl}"
    ;;
  *.jsonl)
    IFEVAL_EVAL_SPLIT="${_BASENAME%.jsonl}"
    ;;
  *)
    IFEVAL_EVAL_SPLIT="test"
    ;;
esac
export IFEVAL_SPLIT="${IFEVAL_SPLIT:-${IFEVAL_EVAL_SPLIT}}"
# Vendored verifier never touches the network for verification; this
# flag silences the NLTK auto-downloader inside subprocess workers.
export IFEVAL_OFFLINE="${IFEVAL_OFFLINE:-1}"

EVAL_COUNT=$(wc -l < "$EVAL_FILE" | tr -d ' ')
ood_export_llm_envs

# ─── Run group identifier ────────────────────────────────────────────────────
_MODEL_SLUG=$(ood_model_slug "${MODEL_ID:-default}")
RUN_GROUP="${RUN_GROUP:-ifeval_ood_${_MODEL_SLUG}_$(date +%Y%m%d_%H%M%S)}"

# ─── Header ──────────────────────────────────────────────────────────────────
echo "══════════════════════════════════════════════════════════"
echo "  IFEval OOD evaluation (two-stage)"
echo "══════════════════════════════════════════════════════════"
ood_kv "Run group" "${RUN_GROUP}"
ood_kv "Benchmark" "ifeval"
ood_kv "Eval dataset" "${EVAL_FILE}"
ood_kv "Eval split key" "${IFEVAL_SPLIT}"
ood_kv "Episodes" "${OOD_EPISODES:-${EVAL_COUNT}} / ${EVAL_COUNT}"
ood_kv "Parallel workers" "${OOD_PARALLEL:-100}"
ood_kv "Max turns" "${OOD_MAX_TURNS:-20}"
ood_kv "Stage 1 (static)" "$([[ ${RUN_STATIC:-1} != 0 ]] && echo "ON" || echo "skip")"
ood_kv "Stage 2 (checkpoint)" "$([[ ${RUN_CHECKPOINT:-1} != 0 ]] && echo "ON" || echo "skip")"
[[ -n "${CHECKPOINT_DIR:-}" ]] && ood_kv "Checkpoint dir" "${CHECKPOINT_DIR}"
ood_kv "LLM provider" "${LLM_PROVIDER}"
ood_kv "Agent model" "${MODEL_ID:-default}"
echo "══════════════════════════════════════════════════════════"

# ─── Run ─────────────────────────────────────────────────────────────────────
export OOD_BENCHMARK="ifeval"
export OOD_TASK_URI="ifeval:${IFEVAL_SPLIT}"
export OOD_EPISODES="${OOD_EPISODES:-${EVAL_COUNT}}"
export OOD_PARALLEL="${OOD_PARALLEL:-100}"
export OOD_MAX_TURNS="${OOD_MAX_TURNS:-20}"
export OOD_RUN_GROUP="$RUN_GROUP"
ood_run_two_stages
