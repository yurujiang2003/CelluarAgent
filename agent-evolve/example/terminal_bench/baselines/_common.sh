#!/usr/bin/env bash
# example/terminal_bench/baselines/_common.sh — shared setup for Terminal-Bench
# baseline launchers (Fewshots / TextGrad / EvoPrompt / GEPA).
#
# Source this file from each baseline runner to get:
#   * Repo root pinned to ${REPO_ROOT}
#   * TB-2 held-out eval-split detection (val18 + test70)
#   * Proxy env normalization
#   * MODEL_ID auto-loaded from .env if not already set
#   * Helpers: bal_log, bal_run_python, bal_summary, preflight_docker_images
#
# Pool naming for TB:
#   train       — TB-1 train_instances.jsonl (train-only)
#   val18       — TB-2 eval_split/val_instances.jsonl  (18 OOD held-out)
#   test70      — TB-2 eval_split/test_instances.jsonl (70 OOD held-out)
#   test/full   — legacy TB-2 test_instances.jsonl (88 tasks, kept for back-compat)
#
# Variables a caller MUST define before sourcing:
#   BASELINE_NAME    short slug, e.g. "fewshots", "textgrad"
# Variables a caller MUST define before invoking helpers:
#   RUN_DIR          absolute path of <output_dir>/<run_name>

set -euo pipefail

# ─── Paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"   # agent-evolve/
TB1_DATA_DIR="${REPO_ROOT}/environment/tasks/terminal_bench/data"
TB2_DATA_DIR="${REPO_ROOT}/environment/tasks/terminal_bench_2/data"
TB2_EVAL_SPLIT_DIR="${TB2_DATA_DIR}/eval_split"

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
# its results.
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

# ─── TB-1 train + TB-2 held-out eval-split auto-detection ────────────────────
if [[ ! -f "${TB1_DATA_DIR}/train_instances.jsonl" ]]; then
  echo "ERROR: ${TB1_DATA_DIR}/train_instances.jsonl not found." >&2
  echo "Run: python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py" >&2
  exit 1
fi
if [[ ! -f "${TB2_DATA_DIR}/test_instances.jsonl" ]]; then
  echo "ERROR: ${TB2_DATA_DIR}/test_instances.jsonl not found." >&2
  echo "Run: python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py" >&2
  exit 1
fi
if [[ ! -f "${TB2_EVAL_SPLIT_DIR}/val_instances.jsonl" || ! -f "${TB2_EVAL_SPLIT_DIR}/test_instances.jsonl" ]]; then
  echo "ERROR: TB-2 held-out eval split not found at ${TB2_EVAL_SPLIT_DIR}/" >&2
  echo "Run: python environment/tasks/terminal_bench_2/scripts/split_tb2_dataset.py \\" >&2
  echo "        --source ${TB2_DATA_DIR}/test_instances.jsonl \\" >&2
  echo "        --out-dir ${TB2_EVAL_SPLIT_DIR} \\" >&2
  echo "        --seed 12345 --val-frac 0.2" >&2
  exit 1
fi

# Sentinel size sanity (held-out split is locked at val=18 / test=70 by
# the project-wide seed=12345, val_frac=0.2 protocol). Fail fast if the
# split has drifted — paper-grade reporting requires the locked sizes.
_VAL18_COUNT=$(wc -l < "${TB2_EVAL_SPLIT_DIR}/val_instances.jsonl" | tr -d ' ')
_TEST70_COUNT=$(wc -l < "${TB2_EVAL_SPLIT_DIR}/test_instances.jsonl" | tr -d ' ')
if [[ "${_VAL18_COUNT}" != "18" || "${_TEST70_COUNT}" != "70" ]]; then
  if [[ "${ALLOW_SPLIT_DRIFT:-0}" != "1" ]]; then
    echo "ERROR: held-out split sizes are off (val=${_VAL18_COUNT}, test=${_TEST70_COUNT})." >&2
    echo "       Expected val=18 / test=70 under seed=12345 / val_frac=0.2 protocol." >&2
    echo "       Re-run split_tb2_dataset.py or set ALLOW_SPLIT_DRIFT=1 to bypass." >&2
    exit 1
  else
    echo "WARNING: held-out split sizes look off (val=${_VAL18_COUNT}, test=${_TEST70_COUNT}); ALLOW_SPLIT_DRIFT=1 set." >&2
  fi
fi

# Defaults the TB env code reads. ``TB_SPLIT=train`` is required for TB-1
# train pool; ``TB2_SPLIT=test`` + per-pool ``TB2_LOCAL_DATASET`` route
# val18 / test70 through the held-out split. Adapter handles it.
export TB_LOCAL_DATASET="${TB_LOCAL_DATASET:-${TB1_DATA_DIR}}"
export TB2_LOCAL_DATASET="${TB2_LOCAL_DATASET:-${TB2_DATA_DIR}}"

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
# perhentian has 12-doc Docker capacity; star has 30+. Pick 15 for safety
# and let callers raise it.
export BAL_MAX_WORKERS="${BAL_MAX_WORKERS:-15}"

# Single root for all baseline runs so each baseline keeps its own folder
# (e.g. ``baseline_runs/textgrad/textgrad_<MODEL>_<TIMESTAMP>/``).
export BASELINE_OUTPUT_ROOT="${BASELINE_OUTPUT_ROOT:-${REPO_ROOT}/baseline_runs}"

# Baseline runner timestamp + run_name slug helpers.
RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"

bal_log() {
  local msg="[$(date '+%H:%M:%S')] $*"
  echo "${msg}"
  if [[ -n "${BAL_RUN_LOG:-}" ]]; then
    mkdir -p "$(dirname "${BAL_RUN_LOG}")"
    echo "${msg}" >> "${BAL_RUN_LOG}"
  fi
}

# Default progress filter for terminal output during multi-hour runs.
BAL_PROGRESS_RE_DEFAULT='ep=|score=|fitness=|^Step |^Cycle |^=== |^--- |^Stage |Finished|Mean |Best |Resolved |Patch |Avg |Improvement|FAIL|ERROR|WARN|^val_(mini|small|test)|^val mean|episodes\?$|episode [0-9]+ done|init slot|val slot|gen [0-9]+ done|slot=[0-9]+|reward='
BAL_PROGRESS_RE="${BAL_PROGRESS_RE:-${BAL_PROGRESS_RE_DEFAULT}}"

bal_run_python() {
  # Run a Python entrypoint with full stdout+stderr written to the stage log
  # file. On the terminal we still show a live progress pulse.
  # Set BAL_QUIET=1 to silence terminal entirely.
  local stage_log="$1"; shift
  mkdir -p "$(dirname "${stage_log}")"
  bal_log "Stage start: ${stage_log}"
  bal_log "  monitor   : tail -f ${stage_log}"

  local rc=0
  if [[ "${BAL_QUIET:-0}" == "1" ]]; then
    "$@" >> "${stage_log}" 2>&1 || rc=$?
  else
    # IMPORTANT: do NOT add `|| true` after the pipeline — it would reset
    # PIPESTATUS to reflect `true`'s exit code (always 0), masking real
    # failures of "$@". With `set +e`, an unexpected pipe failure is
    # already non-fatal; we capture PIPESTATUS[0] which holds the actual
    # exit code of the head command of the pipeline.
    set +e
    "$@" 2>&1 | tee -a "${stage_log}" | grep -E --line-buffered "${BAL_PROGRESS_RE}"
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
  # $1: jsonl file with task_id-bearing rows (TB instance schema)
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
    iid = inst.get("task_id") or inst.get("instance_id") or "<unknown>"
    img = inst.get("docker_image") or inst.get("image_name")
    if img is None:
        # TB tasks build their image on demand at episode start; missing
        # `docker_image` is normal for TB. Skip the inspect.
        continue
    r = subprocess.run(
        ["docker", "image", "inspect", img],
        capture_output=True, timeout=10, check=False,
    )
    if r.returncode != 0:
        missing += 1
        if missing <= 3:
            print(f"  MISSING: {img} (task={iid})", file=sys.stderr)
print(missing)
PY
)
  local miss_count
  miss_count=$(echo "${missing}" | tail -1)
  if [[ "${miss_count}" =~ ^[0-9]+$ ]] && [[ "${miss_count}" -gt 0 ]]; then
    echo "${missing}" | head -n -1
    bal_log "WARNING: ${miss_count} image(s) missing locally."
    if [[ "${ALLOW_MISSING_IMAGES:-1}" != "1" ]]; then
      read -r -p "Continue anyway? [y/N] " ans
      [[ "${ans,,}" == "y" ]] || { bal_log "Aborted."; exit 1; }
    fi
  else
    bal_log "  All target images present (or build-on-demand)."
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

cleanup_tb_containers() {
  # Kill ONLY containers created by THIS launcher invocation. Each launcher
  # tags containers with a unique prefix (see register_baseline_cleanup
  # below). TB compose project names are also derived from this prefix where
  # the runner supports it — see ``DockerSession`` / ``compose -p`` handling.
  #
  # Container name patterns from docker_utils.py:
  #   TB-1: agent-evolve-tb-<TB_PREFIX_TAG>-<safe_id>-<uuid>-client
  #   TB-2: agent-evolve-tb2-<TB_PREFIX_TAG>-<safe_id>-<uuid>-client
  # so we filter on BOTH the `tb-` and `tb2-` namespaces.
  local tag="${TB_PREFIX_TAG:-}"
  if [[ -z "${tag}" ]]; then
    return 0
  fi
  local cids
  cids=$(docker ps -q \
      --filter "name=agent-evolve-tb-${tag}-" \
      --filter "name=agent-evolve-tb2-${tag}-" 2>/dev/null || true)
  if [[ -n "${cids}" ]]; then
    bal_log "Killing $(echo "${cids}" | wc -l | tr -d ' ') container(s) (tag=${tag})..."
    echo "${cids}" | xargs -r docker kill >/dev/null 2>&1 || true
  fi
}

register_baseline_cleanup() {
  # Called by each launcher AFTER it has set RUN_NAME / RUN_DIR. Generates a
  # per-launcher unique container prefix; the prefix is launcher-instance-
  # unique so simultaneous launchers in different terminals get disjoint
  # container namespaces.
  #
  # Also pre-creates the canonical resume directory ``${RUN_DIR}/episode_cache``
  # so each baseline starts with a stable on-disk anchor for cross-stage
  # caching (the runner consults it when --cache-dir is supported; otherwise
  # the directory is still useful for offline aggregation tools).
  if [[ -z "${RUN_DIR:-}" ]]; then
    bal_log "ERROR: register_baseline_cleanup called before RUN_DIR was set."
    exit 1
  fi
  mkdir -p "${RUN_DIR}/logs" "${RUN_DIR}/episode_cache"

  local launcher_id
  launcher_id="${BASELINE_NAME:-bal}-l${$}-${RUN_TIMESTAMP}"
  # TB_PREFIX_TAG is read by terminal_bench{,_2}/docker_utils.py at session
  # start to namespace container/compose-project names. TB_CONTAINER_PREFIX
  # mirrors the resulting full prefix for the cleanup matcher below.
  export TB_PREFIX_TAG="${launcher_id}"
  export TB_CONTAINER_PREFIX="agent-evolve-tb-${TB_PREFIX_TAG}"
  trap 'cleanup_tb_containers' EXIT INT TERM
  bal_log "Container namespace: ${TB_CONTAINER_PREFIX}"
  bal_log "Resume cache dir   : ${RUN_DIR}/episode_cache"
}
