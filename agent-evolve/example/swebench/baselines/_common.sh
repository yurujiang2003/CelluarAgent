#!/usr/bin/env bash
# example/swebench/baselines/_common.sh — shared setup for SWE-Bench baseline
# launchers (Fewshots / TextGrad / EvoPrompt / Reflexion / GEPA).
#
# Source this file from each baseline runner to get:
#   * Repo root pinned to ${REPO_ROOT}
#   * SWEBENCH_LOCAL_DATASET autodetected
#   * SWEBENCH_SUBSET / SWEBENCH_SPLIT autodetected from manifest.json
#   * SWEBENCH_OFFLINE=1 by default
#   * Proxy env normalization (matches main run_swebench_*.sh launchers)
#   * MODEL_ID auto-loaded from .env if not already set
#   * Helpers: bal_log, bal_summary, preflight_docker_images
#
# Variables a caller MUST define before sourcing:
#   BASELINE_NAME    short slug, e.g. "fewshots", "textgrad"
# Variables a caller MUST define before invoking helpers:
#   RUN_DIR          absolute path of <output_dir>/<run_name>
#   EPISODE_COUNT    number of episodes the helper should preflight images for
#                    (defaults to all train+val if unset)

set -euo pipefail

# ─── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"   # agent-evolve/
LOCAL_DATA_DIR="${REPO_ROOT}/environment/tasks/swebench/data"

cd "${REPO_ROOT}"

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

# ─── MODEL_ID from .env when shell doesn't have it ───────────────────────────
if [[ -z "${MODEL_ID:-}" && -f "${REPO_ROOT}/.env" ]]; then
  _env_model_id=$(python3 - <<'PY'
from pathlib import Path
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("MODEL_ID="):
        print(line.split("=", 1)[1].strip().strip("\"").strip("'"))
        break
PY
)
  [[ -n "${_env_model_id}" ]] && export MODEL_ID="${_env_model_id}"
fi

_MODEL_SLUG=$(python3 -c \
  'import re, sys; print(re.sub(r"[^A-Za-z0-9._-]+", "_", sys.argv[1] or "default").strip("_") or "default")' \
  "${MODEL_ID:-default}")

# ─── SWE-Bench dataset auto-detection ────────────────────────────────────────
if [[ ! -f "${LOCAL_DATA_DIR}/train_instances.jsonl" ]]; then
  echo "ERROR: ${LOCAL_DATA_DIR}/train_instances.jsonl not found." >&2
  echo "Run: python environment/tasks/swebench/scripts/prepare_swebench_dataset.py" >&2
  exit 1
fi
export SWEBENCH_LOCAL_DATASET="${LOCAL_DATA_DIR}"
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-1}"

_MANIFEST="${LOCAL_DATA_DIR}/manifest.json"
if [[ -f "${_MANIFEST}" ]]; then
  if [[ -z "${SWEBENCH_SUBSET:-}" ]]; then
    SWEBENCH_SUBSET=$(python3 -c \
      "import json; m=json.load(open('${_MANIFEST}')); print(m.get('train',{}).get('subset','lite'))" \
      2>/dev/null || true)
  fi
  if [[ -z "${SWEBENCH_SPLIT:-}" ]]; then
    SWEBENCH_SPLIT=$(python3 -c \
      "import json; m=json.load(open('${_MANIFEST}')); print(m.get('train',{}).get('split','test'))" \
      2>/dev/null || true)
  fi
fi
export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-test}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"

# ─── LLM provider env (passed through to baseline runners) ───────────────────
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

# Default parallel knob, can be overridden per-baseline.
export BAL_MAX_WORKERS="${BAL_MAX_WORKERS:-15}"

# Single root for all baseline runs so each baseline keeps its own folder
# (e.g. ``baseline_runs/textgrad/textgrad_<MODEL>_<TIMESTAMP>/``). Override by
# setting BASELINE_OUTPUT_ROOT in the calling shell.
export BASELINE_OUTPUT_ROOT="${BASELINE_OUTPUT_ROOT:-${REPO_ROOT}/baseline_runs}"

# Baseline runner timestamp + run_name slug helpers.
RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"

bal_log() {
  # Banner-line printed to stdout (always visible) and mirrored to the run log.
  local msg="[$(date '+%H:%M:%S')] $*"
  echo "${msg}"
  if [[ -n "${BAL_RUN_LOG:-}" ]]; then
    mkdir -p "$(dirname "${BAL_RUN_LOG}")"
    echo "${msg}" >> "${BAL_RUN_LOG}"
  fi
}

bal_run_python() {
  # Run a Python entrypoint with stdout+stderr redirected ONLY to the log
  # file; on the terminal we just print start/end banners and a tail hint.
  # All baseline launchers use this so the terminal stays quiet during
  # multi-hour runs and full output lives on disk under the run dir.
  local stage_log="$1"; shift
  mkdir -p "$(dirname "${stage_log}")"
  bal_log "Stage start: ${stage_log}"
  bal_log "  monitor   : tail -f ${stage_log}"
  local rc=0
  if "$@" >> "${stage_log}" 2>&1; then
    bal_log "Stage done : ${stage_log}"
  else
    rc=$?
    bal_log "Stage FAIL : exit=${rc} log=${stage_log}"
  fi
  return ${rc}
}

preflight_docker_images() {
  # $1: jsonl file with instance_id-bearing rows
  # $2: optional max number of instances to check (0 = all)
  local jsonl="$1"
  local limit="${2:-0}"
  if [[ ! -f "${jsonl}" ]]; then
    echo "preflight: missing ${jsonl}, skipping image check." >&2
    return 0
  fi
  bal_log "Checking Docker images for ${jsonl}${limit:+ (first ${limit})} ..."
  local missing
  missing=$(python3 - "${jsonl}" "${limit}" <<'PY'
import json, subprocess, sys
jsonl, limit = sys.argv[1], int(sys.argv[2])
with open(jsonl) as f:
    instances = [json.loads(l) for l in f if l.strip()]
if limit > 0:
    instances = instances[:limit]
missing = 0
for inst in instances:
    iid = inst["instance_id"]
    img = inst.get("image_name") or inst.get("docker_image")
    if img is None:
        img = f'docker.io/swebench/sweb.eval.x86_64.{iid.replace("__", "_1776_")}:latest'.lower()
    r = subprocess.run(
        ["docker", "image", "inspect", img],
        capture_output=True, timeout=10, check=False,
    )
    if r.returncode != 0:
        missing += 1
        if missing <= 3:
            print(f"  MISSING: {img}", file=sys.stderr)
print(missing)
PY
)
  local miss_count
  miss_count=$(echo "${missing}" | tail -1)
  if [[ "${miss_count}" =~ ^[0-9]+$ ]] && [[ "${miss_count}" -gt 0 ]]; then
    echo "${missing}" | head -n -1
    bal_log "WARNING: ${miss_count} image(s) missing locally."
    bal_log "Run: python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path ${LOCAL_DATA_DIR}"
    if [[ "${ALLOW_MISSING_IMAGES:-0}" != "1" ]]; then
      read -r -p "Continue anyway? [y/N] " ans
      [[ "${ans,,}" == "y" ]] || { bal_log "Aborted."; exit 1; }
    fi
  else
    bal_log "  All target images present."
  fi
}

bal_summary() {
  # $1: human title for the summary banner
  # $2: results.json or summary.json
  # $3: best_prompt.txt (optional)
  local title="$1"; local results="$2"; local best="${3:-}"
  echo
  echo "════════════════════════════════════════════════════════════════════"
  echo "  ${title}"
  echo "════════════════════════════════════════════════════════════════════"
  echo "  Run dir       : ${RUN_DIR}"
  echo "  Logs          : ${RUN_DIR}/logs/"
  echo "  Cache         : ${RUN_DIR}/episode_cache/"
  echo "  Results       : ${results}"
  [[ -n "${best}" && -f "${best}" ]] && echo "  Best prompt   : ${best}"
  echo "════════════════════════════════════════════════════════════════════"
}

cleanup_swebench_containers() {
  # Belt-and-suspenders: kill any agent-evolve-swebench-* containers still
  # running. The Python ``run_episodes_for_prompt`` helper already invokes
  # this between parallel batches and on atexit, but if the shell script
  # itself is interrupted (SIGKILL from OOM killer, kill -9 etc.) the
  # atexit hook never fires. This shell-level reaper guarantees no SWE-Bench
  # container survives past ``trap`` invocation regardless of how Python
  # exits. Mirrors ``main._cleanup_orphan_containers``.
  local cids
  cids=$(docker ps -q --filter "name=agent-evolve-swebench" 2>/dev/null || true)
  if [[ -n "${cids}" ]]; then
    bal_log "Killing $(echo "${cids}" | wc -l | tr -d ' ') leftover swebench container(s)..."
    echo "${cids}" | xargs -r docker kill >/dev/null 2>&1 || true
  fi
}

# Ensure containers are reaped on every exit path (success, failure, signal).
# Each baseline launcher gets this trap automatically by sourcing _common.sh.
trap 'cleanup_swebench_containers' EXIT INT TERM
