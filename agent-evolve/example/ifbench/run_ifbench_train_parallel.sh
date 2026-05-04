#!/usr/bin/env bash
# run_ifbench_train_parallel.sh — Parallel training experiment on IFBench.
#
# Trains agent-evolve's reflection / evolution loop against the
# 100-prompt IFBench train pool. Episodes within each evolve cycle are
# run concurrently via ``--parallel-episodes``.
#
# IFBench has NO Docker dependency: every constraint is verified by a
# deterministic Python function (vendored under
# ``environment/tasks/ifbench/ifbench_lib/``). The launcher therefore
# skips the SWE-Bench-style image pre-flight and only ensures the local
# JSONL splits exist.
#
# Auto-resume: if the requested ``EXPERIMENT`` already has a run
# directory under ``monitor/raw_logs/<EXPERIMENT>/``, the launcher
# automatically appends ``--resume`` so main.py picks up where it left
# off. Pass ``RESUME=0`` to override and start fresh anyway.
#
# Prerequisites:
#   - Local data prepared (from agent-evolve/):
#       python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py
#
# Usage:
#   bash example/ifbench/run_ifbench_train_parallel.sh
#   PARALLEL=10 bash example/ifbench/run_ifbench_train_parallel.sh
#   EPISODES=20 EXPERIMENT=my_run \
#     bash example/ifbench/run_ifbench_train_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# ─── Normalize proxy env vars (httpx requires scheme) ─────────────────────────
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# ─── Local dataset detection ──────────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/ifbench/dataset"
TRAIN_FILE="${LOCAL_DATA_DIR}/ifbench_train.jsonl"
if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "ERROR: ${TRAIN_FILE} not found." >&2
  echo "Run: python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py" >&2
  exit 1
fi
TRAIN_COUNT=$(wc -l < "$TRAIN_FILE" | tr -d ' ')

export IFBENCH_LOCAL_DATASET="${IFBENCH_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"
export IFBENCH_SPLIT="${IFBENCH_SPLIT:-train}"
# Vendored verifier never touches the network for verification; this
# flag silences the NLTK auto-downloader inside subprocess workers.
export IFBENCH_OFFLINE="${IFBENCH_OFFLINE:-1}"

# ─── Experiment parameters ────────────────────────────────────────────────────
if [[ -z "${MODEL_ID:-}" && -f ".env" ]]; then
  _env_model_id=$(python3 -c 'from pathlib import Path
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("MODEL_ID="):
        print(line.split("=", 1)[1].strip().strip("\"").strip("'"'"'"))
        break
' 2>/dev/null || true)
  [[ -n "$_env_model_id" ]] && MODEL_ID="$_env_model_id"
fi
export MODEL_ID="${MODEL_ID:-}"
_MODEL_SLUG=$(python3 -c 'import re,sys; print(re.sub(r"[^A-Za-z0-9._-]+", "_", sys.argv[1] or "default").strip("_") or "default")' "${MODEL_ID:-default}")
EXPERIMENT="${EXPERIMENT:-ifbench_train_parallel_${_MODEL_SLUG}_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-${TRAIN_COUNT}}"
EVOLVE_EVERY="${EVOLVE_EVERY:-5}"
MAX_TURNS="${MAX_TURNS:-12}"
PARALLEL="${PARALLEL:-${EVOLVE_EVERY}}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"
# Resume policy:
#   - RESUME=1 (or unset, default): auto-detect by checking
#     monitor/raw_logs/${EXPERIMENT}; resume if it already exists.
#   - RESUME=0: never resume (forces fresh run; will create a new
#     suffixed dir if EXPERIMENT collides — main.py's standard
#     behavior when --resume is absent).
RESUME="${RESUME:-1}"
EXPERIMENT_DIR="monitor/raw_logs/${EXPERIMENT}"

# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  export OPENAI_BASE_URL
else
  unset OPENAI_BASE_URL 2>/dev/null || true
fi
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

# ─── Build command ───────────────────────────────────────────────────────────
CMD=(
    python main.py
    --evolve
    --experiment "$EXPERIMENT"
    --task "ifbench:train"
    --episodes "$EPISODES"
    --evolve-every "$EVOLVE_EVERY"
    --max-turns "$MAX_TURNS"
    --parallel-episodes "$PARALLEL"
)

if [[ -n "$SAVE_MESSAGES" ]]; then
    CMD+=(--save-messages)
fi

# Auto-resume when EXPERIMENT_DIR already exists. Honors RESUME=0 to
# bypass when the user explicitly wants a fresh run.
if [[ "$RESUME" != "0" ]] && [[ -d "$EXPERIMENT_DIR" ]]; then
    echo "AUTO-RESUME: detected existing ${EXPERIMENT_DIR}; appending --resume."
    CMD+=(--resume)
fi

echo "══════════════════════════════════════════════════════════"
echo "  IFBench training (parallel)"
echo "  Experiment        : $EXPERIMENT"
echo "  Train pool size   : $TRAIN_COUNT"
echo "  Episodes          : $EPISODES"
echo "  Evolve every      : $EVOLVE_EVERY"
echo "  Parallel workers  : $PARALLEL"
echo "  Max turns         : $MAX_TURNS"
echo "  LLM provider      : ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID          : ${MODEL_ID}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  echo "  OpenAI base URL   : ${OPENAI_BASE_URL}"
else
  echo "  OpenAI base URL   : (unset — default api.openai.com; set OPENAI_BASE_URL for OpenRouter etc.)"
fi
echo "  ── IFBench ──"
echo "  Local dataset     : ${IFBENCH_LOCAL_DATASET}"
echo "  Split             : ${IFBENCH_SPLIT}"
echo "  Offline mode      : ${IFBENCH_OFFLINE}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
