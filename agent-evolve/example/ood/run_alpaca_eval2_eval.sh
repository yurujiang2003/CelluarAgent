#!/usr/bin/env bash
# example/ood/run_alpaca_eval2_eval.sh — Two-stage OOD eval on AlpacaEval 2.0.
#
# AlpacaEval 2.0 uses the SAME 805 prompts as 1.0, but compares the
# agent against a much stronger reference (``gpt-4-1106-preview``
# instead of ``text-davinci-003``). All other plumbing — judge prompt,
# pipeline, env class, runtime handler — is shared with the 1.0 script;
# the only difference is the ``ALPACAEVAL_VARIANT`` pin and the dataset
# file we read. This is also why the 2.0 result is typically MUCH lower
# than the 1.0 result for the same agent: the bar is higher.
#
# See ``run_alpaca_eval_eval.sh`` for the full LLM judge documentation
# (cost, regional restrictions, override env vars, recommended
# providers). All of that applies identically here.
#
# Stage 1: static model (no skills loaded)        on alpaca_eval_2_test (100 prompts)
# Stage 2: same eval with a specified skill checkpoint loaded
#
# Both stages run by default; toggle with RUN_STATIC=0 / RUN_CHECKPOINT=0.
#
# Usage:
#
#   CHECKPOINT_DIR=monitor/raw_logs/ifbench_glm_all/skill_files/0100_after_cycle_100 \
#     bash example/ood/run_alpaca_eval2_eval.sh
#
#   RUN_CHECKPOINT=0 \
#     bash example/ood/run_alpaca_eval2_eval.sh
#
#   ALPACAEVAL_JUDGE_MODEL=qwen/qwen3-235b-a22b CHECKPOINT_DIR=… \
#     bash example/ood/run_alpaca_eval2_eval.sh
#
#   EVAL_DATASET_FILE=alpaca_eval_2_full.jsonl CHECKPOINT_DIR=… \
#     bash example/ood/run_alpaca_eval2_eval.sh

set -euo pipefail
cd "$(dirname "$0")/../.."
source "example/ood/_common.sh"

# ─── Variant pin ─────────────────────────────────────────────────────────────
export ALPACAEVAL_VARIANT="alpaca_eval_2"

# ─── Dataset selection ────────────────────────────────────────────────────────
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-environment/tasks/alpaca_eval/dataset}"
EVAL_DATASET_FILE="${EVAL_DATASET_FILE:-alpaca_eval_2_test.jsonl}"
EVAL_FILE="${LOCAL_DATA_DIR}/${EVAL_DATASET_FILE}"

if [[ ! -f "$EVAL_FILE" ]]; then
  echo "ERROR: evaluation dataset not found: $EVAL_FILE" >&2
  echo "Run: python environment/tasks/alpaca_eval/scripts/prepare_alpaca_eval_dataset.py" >&2
  echo "Available files under ${LOCAL_DATA_DIR}:" >&2
  ls -1 "${LOCAL_DATA_DIR}"/*.jsonl 2>/dev/null | sed 's,^,  ,' >&2 || true
  exit 1
fi

export ALPACAEVAL_LOCAL_DATASET="${ALPACAEVAL_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"
# Derive the split name from the filename: alpaca_eval_2_test.jsonl → test.
_BASENAME="$(basename "$EVAL_DATASET_FILE")"
case "$_BASENAME" in
  alpaca_eval_2_*.jsonl)
    _STEM="${_BASENAME#alpaca_eval_2_}"
    ALPACAEVAL_EVAL_SPLIT="${_STEM%.jsonl}"
    ;;
  *.jsonl)
    ALPACAEVAL_EVAL_SPLIT="${_BASENAME%.jsonl}"
    ;;
  *)
    ALPACAEVAL_EVAL_SPLIT="test"
    ;;
esac
export ALPACAEVAL_SPLIT="${ALPACAEVAL_SPLIT:-${ALPACAEVAL_EVAL_SPLIT}}"

EVAL_COUNT=$(wc -l < "$EVAL_FILE" | tr -d ' ')
ood_export_llm_envs

# ─── Run group identifier ────────────────────────────────────────────────────
_MODEL_SLUG=$(ood_model_slug "${MODEL_ID:-default}")
RUN_GROUP="${RUN_GROUP:-alpaca_eval2_ood_${_MODEL_SLUG}_$(date +%Y%m%d_%H%M%S)}"

# ─── Header ──────────────────────────────────────────────────────────────────
echo "══════════════════════════════════════════════════════════"
echo "  AlpacaEval 2.0 OOD evaluation (two-stage)"
echo "══════════════════════════════════════════════════════════"
ood_kv "Run group" "${RUN_GROUP}"
ood_kv "Benchmark" "alpaca_eval_2 (vs gpt-4-1106-preview)"
ood_kv "Eval dataset" "${EVAL_FILE}"
ood_kv "Eval split key" "${ALPACAEVAL_SPLIT}"
ood_kv "Episodes" "${OOD_EPISODES:-${EVAL_COUNT}} / ${EVAL_COUNT}"
ood_kv "Parallel workers" "${OOD_PARALLEL:-100}"
ood_kv "Max turns" "${OOD_MAX_TURNS:-20}"
ood_kv "Stage 1 (static)" "$([[ ${RUN_STATIC:-1} != 0 ]] && echo "ON" || echo "skip")"
ood_kv "Stage 2 (checkpoint)" "$([[ ${RUN_CHECKPOINT:-1} != 0 ]] && echo "ON" || echo "skip")"
[[ -n "${CHECKPOINT_DIR:-}" ]] && ood_kv "Checkpoint dir" "${CHECKPOINT_DIR}"
ood_kv "LLM provider" "${LLM_PROVIDER}"
ood_kv "Agent model" "${MODEL_ID:-default}"
ood_kv "Judge model" "${ALPACAEVAL_JUDGE_MODEL:-(auto, see judge.py)}"
ood_kv "Judge base URL" "${ALPACAEVAL_JUDGE_BASE_URL:-${OPENAI_BASE_URL:-(default OpenAI)}}"
echo "══════════════════════════════════════════════════════════"

# ─── Run ─────────────────────────────────────────────────────────────────────
export OOD_BENCHMARK="alpaca_eval_2"
export OOD_TASK_URI="alpaca_eval_2:${ALPACAEVAL_SPLIT}"
export OOD_EPISODES="${OOD_EPISODES:-${EVAL_COUNT}}"
export OOD_PARALLEL="${OOD_PARALLEL:-100}"
export OOD_MAX_TURNS="${OOD_MAX_TURNS:-20}"
export OOD_RUN_GROUP="$RUN_GROUP"
ood_run_two_stages
