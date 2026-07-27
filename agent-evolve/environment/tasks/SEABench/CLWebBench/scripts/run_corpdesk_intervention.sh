#!/usr/bin/env bash
# Atom-overlap intervention for CorpDesk (CELL-PARALLEL, ISO-validate style).
#
# Launches every (selection × history_k) cell concurrently, with the
# available SERVER_URLS evenly partitioned across cells. Each cell calls
# `run_intervention_validate`, which still uses task-level parallelism
# inside its slice — so when more URLs are provided than cells, both
# levels of parallelism kick in. When URL count == cell count (the
# common case) each cell runs sequentially over its single URL but all
# cells run at the same time.
#
# Required pre-step (run once):
#     python scripts/build_intervention_corpus.py
#
# Common overrides:
#     MODEL_KEY=...   SERVER_URLS=url1,url2,...   HISTORY_K_VALUES=15,30
#     SELECTIONS=max_overlap,min_overlap          SHUFFLE_SEED=14
#
# ISO trajectory source for the offline corpus (used to build it on the
# fly when missing or REBUILD_CORPUS=true):
#     ISO_RUN_DIRS=run_dir_1,run_dir_2,...   (names under AGENTLAB_EXP_ROOT)
#     ISO_SEARCH_ROOT=/path/to/parent_dir    (overrides default search root)
#     ATOMS_FILE=/path/to/task_atoms.json    (overrides default atoms file)
#     REBUILD_CORPUS=true                    (force rebuild)
#
# Constraint: SERVER_URLS count MUST be >= cell count
# (cell count = |HISTORY_K_VALUES| × |SELECTIONS|). Servers must be
# distinct so per-cell server state never collides.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SERVER_URLS="${SERVER_URLS:-http://127.0.0.1:5004,http://127.0.0.1:5005,http://127.0.0.1:5006,http://127.0.0.1:5007}"
ENV_NAME="${ENV_NAME:-corpdesk}"
PACK_PREFIX="${PACK_PREFIX:-corpdesk_v1_}"
TASK_START_ID="${TASK_START_ID:-1}"
TASK_END_ID="${TASK_END_ID:-66}"
MODEL_KEY="${MODEL_KEY:-qwen/qwen3.5-35b-a3b}"
MAX_STEPS="${MAX_STEPS:-60}"
HEADLESS="${HEADLESS:-true}"
SHUFFLE_SEED="${SHUFFLE_SEED:-14}"
HISTORY_AXTREE_MAX_LINES="${HISTORY_AXTREE_MAX_LINES:-10}"
REWARD_MODE="${REWARD_MODE:-fractional}"

HISTORY_K_VALUES="${HISTORY_K_VALUES:-15,30}"
SELECTIONS="${SELECTIONS:-max_overlap,min_overlap,random_overlap}"

# Resolve corpus path (default to repo-relative).
CORPUS_PATH="${CORPUS_PATH:-${HERE}/../analysis/intervention_corpus.json}"

# ISO trajectory source for the corpus. ISO_RUN_DIRS is a CSV of run-dir
# names under AGENTLAB_EXP_ROOT (or the build script's --search-root).
# Leave empty to use the builder's hard-coded defaults.
# REBUILD_CORPUS=true forces a fresh build even if CORPUS_PATH exists.
ISO_RUN_DIRS="${ISO_RUN_DIRS:-}"
REBUILD_CORPUS="${REBUILD_CORPUS:-false}"

if [[ "${REBUILD_CORPUS}" == "true" || ! -f "${CORPUS_PATH}" ]]; then
  echo "Building intervention corpus → ${CORPUS_PATH}"
  build_args=(--out-corpus "${CORPUS_PATH}")
  if [[ -n "${ISO_RUN_DIRS}" ]]; then
    IFS=',' read -r -a _iso_arr <<< "${ISO_RUN_DIRS}"
    build_args+=(--run-dirs "${_iso_arr[@]}")
  fi
  if [[ -n "${ISO_SEARCH_ROOT:-}" ]]; then
    build_args+=(--search-root "${ISO_SEARCH_ROOT}")
  fi
  if [[ -n "${ATOMS_FILE:-}" ]]; then
    build_args+=(--atoms-file "${ATOMS_FILE}")
  fi
  python "${HERE}/build_intervention_corpus.py" "${build_args[@]}"
fi

if [[ ! -f "${CORPUS_PATH}" ]]; then
  echo "Intervention corpus still not found at ${CORPUS_PATH}." >&2
  exit 1
fi
CORPUS_PATH="$(cd "$(dirname "${CORPUS_PATH}")" && pwd)/$(basename "${CORPUS_PATH}")"

HEADLESS_NORMALIZED="$(printf '%s' "${HEADLESS}" | tr '[:upper:]' '[:lower:]')"
case "${HEADLESS_NORMALIZED}" in
  true|1|yes|y)  HEADLESS_FLAG="--headless" ;;
  false|0|no|n)  HEADLESS_FLAG="--no-headless" ;;
  *) echo "Invalid HEADLESS value: ${HEADLESS}. Use true/false." >&2; exit 1 ;;
esac

# Parse the comma-separated lists. Whitespace is trimmed inline (bash 3.2
# on macOS does not support `local -n`).
parse_csv_into() {
  local _raw="$1"
  local _IFS_save="$IFS"
  IFS=','
  # shellcheck disable=SC2206
  local _parts=( ${_raw} )
  IFS="$_IFS_save"
  local _v
  _RESULT=()
  for _v in "${_parts[@]}"; do
    _v="$(printf '%s' "$_v" | tr -d '[:space:]')"
    [[ -n "$_v" ]] && _RESULT+=("$_v")
  done
}

parse_csv_into "${HISTORY_K_VALUES}"; K_LIST=("${_RESULT[@]}")
parse_csv_into "${SELECTIONS}";       SEL_LIST=("${_RESULT[@]}")
parse_csv_into "${SERVER_URLS}";      ALL_URLS=("${_RESULT[@]}")

TOTAL_CELLS=$(( ${#K_LIST[@]} * ${#SEL_LIST[@]} ))
TOTAL_URLS=${#ALL_URLS[@]}

if [[ ${TOTAL_URLS} -lt ${TOTAL_CELLS} ]]; then
  echo "ERROR: cell-parallel mode requires SERVER_URLS count (${TOTAL_URLS}) "      "to be >= cell count (${TOTAL_CELLS} = ${#K_LIST[@]} k × ${#SEL_LIST[@]} sel)." >&2
  echo "Add more SERVER_URLS, or reduce HISTORY_K_VALUES × SELECTIONS." >&2
  exit 1
fi

URLS_PER_CELL=$(( TOTAL_URLS / TOTAL_CELLS ))   # integer floor; remainder URLs unused

run_one_cell() {
  local k="$1"
  local sel="$2"
  local cell_server_urls_csv="$3"
  local cell_workers="$4"
  local cell_first_url="$5"
  local log_path="$6"
  local cell_run_name="${RUN_NAME:-corpdesk-intervention-${TASK_START_ID}-${TASK_END_ID}}-k${k}-${sel}"
  {
    echo
    echo "=================================================================="
    echo "  Intervention cell · k=${k} · selection=${sel}"
    echo "  servers (${cell_workers}): ${cell_server_urls_csv}"
    echo "=================================================================="
    python -m cwb.agentlab.run_intervention_validate \
      --server-url "${cell_first_url}" \
      --server-urls "${cell_server_urls_csv}" \
      --workers "${cell_workers}" \
      --env "${ENV_NAME}" \
      --pack-prefix "${PACK_PREFIX}" \
      --start-id "${TASK_START_ID}" \
      --end-id "${TASK_END_ID}" \
      --model-key "${MODEL_KEY}" \
      --max-steps "${MAX_STEPS}" \
      "${HEADLESS_FLAG}" \
      --shuffle-seed "${SHUFFLE_SEED}" \
      --history-axtree-max-lines "${HISTORY_AXTREE_MAX_LINES}" \
      --reward-mode "${REWARD_MODE}" \
      --history-k "${k}" \
      --selection "${sel}" \
      --corpus-path "${CORPUS_PATH}" \
      --run-name "${cell_run_name}"
  } > "${log_path}" 2>&1
}

# Per-run log dir under AGENTLAB_EXP_ROOT (or repo-local fallback).
EXP_ROOT="${AGENTLAB_EXP_ROOT:-${HERE}/../.agentlab_results}"
LOG_DIR="${EXP_ROOT}/_intervention_logs/$(date +%Y-%m-%d_%H-%M-%S)_corpdesk-${TASK_START_ID}-${TASK_END_ID}"
mkdir -p "${LOG_DIR}"

echo "Cell-parallel intervention: ${TOTAL_CELLS} cells × ${URLS_PER_CELL} server(s) each."
echo "Logs: ${LOG_DIR}/"
echo

cell_idx=0
declare -a PIDS=()
declare -a CELL_LABELS=()
declare -a CELL_LOGS=()

for sel in "${SEL_LIST[@]}"; do
  for k in "${K_LIST[@]}"; do
    start=$(( cell_idx * URLS_PER_CELL ))
    cell_urls=("${ALL_URLS[@]:start:URLS_PER_CELL}")
    cell_csv="$(IFS=,; echo "${cell_urls[*]}")"
    cell_first="${cell_urls[0]}"
    label="k${k}-${sel}"
    log_path="${LOG_DIR}/${label}.log"
    echo "  -> launching cell ${label} on servers: ${cell_csv}"
    run_one_cell "${k}" "${sel}" "${cell_csv}" "${URLS_PER_CELL}" "${cell_first}" "${log_path}" &
    PIDS+=("$!")
    CELL_LABELS+=("${label}")
    CELL_LOGS+=("${log_path}")
    cell_idx=$(( cell_idx + 1 ))
  done
done

echo
echo "All ${#PIDS[@]} cells launched in parallel. Waiting..."

fail=0
for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  label="${CELL_LABELS[$i]}"
  if wait "${pid}"; then
    echo "  [OK]   cell ${label}"
  else
    echo "  [FAIL] cell ${label} — see ${CELL_LOGS[$i]}"
    fail=1
  fi
done

echo
if [[ ${fail} -ne 0 ]]; then
  echo "One or more intervention cells failed. Inspect logs under ${LOG_DIR}/." >&2
  exit 1
fi

echo "Done. Cells produced under \$AGENTLAB_EXP_ROOT — one run dir per (selection, k)."
echo "Compare against the existing ISO baseline cell to bracket pollution / coverage gain."
