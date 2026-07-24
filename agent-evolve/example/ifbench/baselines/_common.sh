#!/usr/bin/env bash
# example/ifbench/baselines/_common.sh — shared setup for IFBench
# baseline launchers (Fewshots / TextGrad / EvoPrompt / Reflexion / GEPA).
#
# Source this file from each baseline runner to get:
#   * Repo root pinned to ${REPO_ROOT}
#   * IFBENCH_LOCAL_DATASET autodetected
#   * IFBENCH_SPLIT defaults inherited from the runner
#   * IFBENCH_OFFLINE=1 by default (verifier is fully Python-side)
#   * Proxy env normalization (matches the main run_ifbench_*.sh launchers)
#   * MODEL_ID auto-loaded from .env if not already set
#   * Helpers: bal_log, bal_summary, bal_run_python, sanitize_run_name
#
# Variables a caller MUST define before sourcing:
#   BASELINE_NAME    short slug, e.g. "fewshots", "textgrad"
# Variables a caller MUST define before invoking helpers:
#   RUN_DIR          absolute path of <output_dir>/<run_name>
#   BAL_RUN_LOG      absolute path for the launcher's run.log

set -euo pipefail

# ─── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"   # agent-evolve/
LOCAL_DATA_DIR="${REPO_ROOT}/environment/tasks/ifbench/dataset"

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

# Sanitization MUST match the Python runners' ``sanitize_name`` (alnum
# + -_ only) so the launcher's RUN_DIR matches where the runner
# actually writes its results.
_MODEL_SLUG=$(python3 -c \
  'import sys
text = sys.argv[1] or "default"
out = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text).strip("_") or "default"
print(out)' \
  "${MODEL_ID:-default}")

sanitize_run_name() {
  python3 -c \
    'import sys
print("".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in sys.argv[1]))' \
    "$1"
}

# ─── IFBench dataset auto-detection ──────────────────────────────────────────
if [[ ! -f "${LOCAL_DATA_DIR}/ifbench_train.jsonl" ]]; then
  echo "ERROR: ${LOCAL_DATA_DIR}/ifbench_train.jsonl not found." >&2
  echo "Run: python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py" >&2
  exit 1
fi
export IFBENCH_LOCAL_DATASET="${LOCAL_DATA_DIR}"
# IFBench's verifier is 100% local Python — never touch the network at
# runtime. The prep script warms the NLTK cache; this flag silences
# subprocess workers' optional download path.
export IFBENCH_OFFLINE="${IFBENCH_OFFLINE:-1}"

# ─── LLM credentials from .env when unset ─────────────────────────────────────
if [[ -f "${REPO_ROOT}/.env" ]]; then
  _bal_env() {
    python3 -c '
from pathlib import Path
import sys
key = sys.argv[1]
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    k, v = line.split("=", 1)
    if k.strip() == key:
        print(v.strip().strip("\"").strip("'"'"'"))
        break
' "$1" 2>/dev/null || true
  }
  [[ -z "${OPENAI_API_KEY:-}" ]] && OPENAI_API_KEY="$(_bal_env OPENAI_API_KEY)"
  [[ -z "${OPENAI_BASE_URL:-}" ]] && OPENAI_BASE_URL="$(_bal_env OPENAI_BASE_URL)"
  [[ -z "${ANTHROPIC_API_KEY:-}" ]] && ANTHROPIC_API_KEY="$(_bal_env ANTHROPIC_API_KEY)"
  [[ -z "${GEMINI_API_KEY:-}" ]] && GEMINI_API_KEY="$(_bal_env GEMINI_API_KEY)"
  [[ -z "${GOOGLE_API_KEY:-}" ]] && GOOGLE_API_KEY="$(_bal_env GOOGLE_API_KEY)"
  unset -f _bal_env
fi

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

# Default parallel knob, can be overridden per-baseline. IFBench
# rollouts are short (single-turn, no Docker) so a higher default is
# safe; keep the same default as SWE-Bench for consistency.
export BAL_MAX_WORKERS="${BAL_MAX_WORKERS:-50}"

# Single root for all baseline runs so each baseline keeps its own
# folder. Override by setting BASELINE_OUTPUT_ROOT in the calling shell.
export BASELINE_OUTPUT_ROOT="${BASELINE_OUTPUT_ROOT:-${REPO_ROOT}/baseline_runs_ifbench}"

RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"

bal_log() {
  local msg="[$(date '+%H:%M:%S')] $*"
  echo "${msg}"
  if [[ -n "${BAL_RUN_LOG:-}" ]]; then
    mkdir -p "$(dirname "${BAL_RUN_LOG}")"
    echo "${msg}" >> "${BAL_RUN_LOG}"
  fi
}

# Default progress filter: shown on terminal while full output goes to
# the log file.
BAL_PROGRESS_RE_DEFAULT='ep=|score=|fitness=|^Step |^Cycle |^=== |^--- |^Stage |Finished|Mean |Best |Resolved |Patch |Avg |Improvement|FAIL|ERROR|WARN|^val_(mini|small15|test35) mean|^val mean|episodes\?$|episode [0-9]+ done|init slot|val slot|gen [0-9]+ done|slot=[0-9]+'
BAL_PROGRESS_RE="${BAL_PROGRESS_RE:-${BAL_PROGRESS_RE_DEFAULT}}"

bal_run_python() {
  local stage_log="$1"; shift
  mkdir -p "$(dirname "${stage_log}")"
  bal_log "Stage start: ${stage_log}"
  bal_log "  monitor   : tail -f ${stage_log}"

  local rc=0
  if [[ "${BAL_QUIET:-0}" == "1" ]]; then
    "$@" >> "${stage_log}" 2>&1 || rc=$?
  else
    set +e
    "$@" 2>&1 | tee -a "${stage_log}" | grep -E --line-buffered "${BAL_PROGRESS_RE}" || true
    rc=${PIPESTATUS[0]}
    set -e
  fi

  if [[ ${rc} -eq 0 ]]; then
    bal_log "Stage done : ${stage_log}"
  else
    bal_log "Stage FAIL : exit=${rc} log=${stage_log}"
  fi
  return ${rc}
}

bal_summary() {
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

# Resume helper — resume is "free" because the per-episode cache under
# ``${RUN_DIR}/episode_cache`` is what every baseline already uses for
# (pool, ep, prompt+max_turns) keyed lookups. Re-running a launcher
# with the SAME RUN_NAME automatically picks up where the previous run
# stopped. We just print a hint when a previous run is detected so the
# user knows resume is engaged.
bal_resume_hint() {
  if [[ -d "${RUN_DIR}/episode_cache" ]]; then
    local cached
    cached=$(find "${RUN_DIR}/episode_cache" -name '*.json' -type f 2>/dev/null | wc -l | tr -d ' ')
    if [[ "${cached:-0}" -gt 0 ]]; then
      bal_log "AUTO-RESUME: ${cached} cached episode(s) found under ${RUN_DIR}/episode_cache; re-using."
    fi
  fi
}
