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

# Sanitization MUST match the Python runners' ``sanitize_name`` (alnum + -_
# only) so the launcher's RUN_DIR matches where the runner actually writes
# its results. A previous version kept ``.`` here but the runners replaced
# it with ``_``, causing RUN_DIR/results.json to be at a different path
# than the runner's actual output.
_MODEL_SLUG=$(python3 -c \
  'import sys
text = sys.argv[1] or "default"
out = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text).strip("_") or "default"
print(out)' \
  "${MODEL_ID:-default}")

sanitize_run_name() {
  # Mirror Python ``sanitize_name`` exactly. Each launcher should pipe its
  # RUN_NAME through this so the launcher-side RUN_DIR matches the runner's
  # own ``output_dir / sanitize(run_name)``.
  python3 -c \
    'import sys
print("".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in sys.argv[1]))' \
    "$1"
}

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

# Default progress filter: shown on terminal while full output goes to the
# log file. Includes per-episode result lines, optimizer step banners,
# stage banners, and any error/summary lines. Override via BAL_PROGRESS_RE.
#
# Examples that match (intentionally conservative — keeps the terminal
# readable during multi-hour runs):
#   "eval ep=12 task=django__... score=0.0000 tools=14"
#   "Step 3/20 train episodes 11-15 (workers=15)"
#   "  init slot 0: fitness=0.5500"
#   "  episode 7 done: best_trial=2 best_score=1.0000 early_stopped=True"
#   "=== Generation 2 ==="
#   "Stage done : .../stage1_train/logs/run.log"
#   any line containing FAIL|ERROR|WARNING|Mean|Best|Resolved
BAL_PROGRESS_RE_DEFAULT='ep=|score=|fitness=|^Step |^Cycle |^=== |^--- |^Stage |Finished|Mean |Best |Resolved |Patch |Avg |Improvement|FAIL|ERROR|WARN|^val_(mini|small15|test35) mean|^val mean|episodes\?$|episode [0-9]+ done|init slot|val slot|gen [0-9]+ done|slot=[0-9]+'
BAL_PROGRESS_RE="${BAL_PROGRESS_RE:-${BAL_PROGRESS_RE_DEFAULT}}"

bal_run_python() {
  # Run a Python entrypoint with full stdout+stderr written to the stage log
  # file. On the terminal we still show a live progress pulse: the lines
  # that match BAL_PROGRESS_RE (per-episode results, step banners, stage
  # banners, errors, summary). Set BAL_QUIET=1 to silence terminal entirely.
  local stage_log="$1"; shift
  mkdir -p "$(dirname "${stage_log}")"
  bal_log "Stage start: ${stage_log}"
  bal_log "  monitor   : tail -f ${stage_log}"

  local rc=0
  if [[ "${BAL_QUIET:-0}" == "1" ]]; then
    "$@" >> "${stage_log}" 2>&1 || rc=$?
  else
    # tee writes the full stream to the log; grep filters a quieter view to
    # the terminal. PIPESTATUS[0] is the python exit code (we don't care
    # about tee/grep returning non-zero on no-match).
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
  # Kill ONLY containers created by THIS launcher invocation. Each launcher
  # tags containers with a unique prefix (see register_baseline_cleanup
  # below), so this trap cannot clobber a sibling baseline running in
  # another terminal. The Python ``run_episodes_for_prompt`` helper already
  # invokes the per-batch reaper, but if the shell script itself is killed
  # (SIGKILL from OOM, kill -9 etc.) the atexit hook never fires; this
  # shell-level reaper is the safety net for that case.
  local prefix="${SWEBENCH_CONTAINER_PREFIX:-}"
  if [[ -z "${prefix}" ]]; then
    # No per-launcher prefix set → don't touch any containers; the global
    # ``agent-evolve-swebench-*`` filter would risk killing other launchers
    # running concurrently. Leave cleanup to Python atexit + container
    # timeouts in that case.
    return 0
  fi
  local cids
  cids=$(docker ps -q --filter "name=${prefix}" 2>/dev/null || true)
  if [[ -n "${cids}" ]]; then
    bal_log "Killing $(echo "${cids}" | wc -l | tr -d ' ') container(s) (prefix=${prefix})..."
    echo "${cids}" | xargs -r docker kill >/dev/null 2>&1 || true
  fi
}

register_baseline_cleanup() {
  # Called by each launcher AFTER it has set RUN_NAME / RUN_DIR. Generates a
  # per-launcher unique container prefix and exports it for Python (via
  # SWEBENCH_CONTAINER_PREFIX) and for the bash trap. This MUST be called
  # before any python rollout starts so DockerSession.start picks it up.
  #
  # The prefix is launcher-instance-unique:
  #   agent-evolve-swebench-l<bash_pid>-<run_timestamp>
  # so simultaneous launchers in different terminals get disjoint container
  # namespaces and cannot reap each other's containers.
  local launcher_id
  launcher_id="${BASELINE_NAME:-bal}-l${$}-${RUN_TIMESTAMP}"
  export SWEBENCH_CONTAINER_PREFIX="agent-evolve-swebench-${launcher_id}"
  trap 'cleanup_swebench_containers' EXIT INT TERM
  bal_log "Container namespace: ${SWEBENCH_CONTAINER_PREFIX}"
}
