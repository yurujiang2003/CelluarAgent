#!/usr/bin/env bash
# run_clwebbench_4baselines_3models.sh — Launch 4 CLWebBench baselines in
# parallel, with 3 base models per baseline.
#
# This wrapper starts the following child launchers concurrently:
#   - textgrad_repro/run_textgrad.sh
#   - gepa_repro/run_gepa.sh
#   - reflexion_repro/run_reflexion.sh
#   - evoprompt_repro/run_evoprompt.sh
#
# Each child launcher already supports MODEL_1 / MODEL_2 / MODEL_3 and will
# run those 3 models in parallel internally.
#
# Usage:
#   bash example/run_clwebbench_4baselines_3models.sh
#
#   CLWEBBENCH_ENV=corpdesk \
#   CLWEBBENCH_REWARD_MODES="binary fractional" \
#   MODEL_1="qwen/qwen3-30b-a3b-instruct-2507" \
#   MODEL_2="deepseek/deepseek-v3.2" \
#   MODEL_3="z-ai/glm-5.1" \
#   bash example/run_clwebbench_4baselines_3models.sh
#
# Optional toggles:
#   ENABLE_TEXTGRAD=1
#   ENABLE_GEPA=1
#   ENABLE_REFLEXION=1
#   ENABLE_EVOPROMPT=1
#
# Notes:
#   - This is a high-concurrency launcher.
#   - Effective concurrency is roughly:
#       enabled_baselines x models x reward_modes
#     and some baselines add their own internal workers.
set -euo pipefail

cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-corpdesk}"
CLWEBBENCH_REWARD_MODES="${CLWEBBENCH_REWARD_MODES:-binary fractional}"

MODEL_1="${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
MODEL_2="${MODEL_2:-deepseek/deepseek-v3.2}"
MODEL_3="${MODEL_3:-z-ai/glm-5.1}"

ENABLE_TEXTGRAD="${ENABLE_TEXTGRAD:-1}"
ENABLE_GEPA="${ENABLE_GEPA:-1}"
ENABLE_REFLEXION="${ENABLE_REFLEXION:-1}"
ENABLE_EVOPROMPT="${ENABLE_EVOPROMPT:-1}"

LOG_DIR="${LOG_DIR:-baseline_logs/clwebbench_4baselines_3models_${RUN_STAMP}}"
mkdir -p "$LOG_DIR"

sanitize_name() {
    printf '%s' "$1" | tr '/:' '__'
}

launch_baseline() {
    local baseline="$1"
    local script_path="$2"
    local log_path="${LOG_DIR}/${baseline}.log"

    echo "Launching ${baseline}"
    echo "  script    : ${script_path}"
    echo "  log       : ${log_path}"

    (
        export BENCHMARKS="clwebbench"
        export CLWEBBENCH_ENV="$CLWEBBENCH_ENV"
        export CLWEBBENCH_REWARD_MODES="$CLWEBBENCH_REWARD_MODES"
        export MODEL_1="$MODEL_1"
        export MODEL_2="$MODEL_2"
        export MODEL_3="$MODEL_3"
        export RUN_STAMP="$RUN_STAMP"
        bash "$script_path"
    ) >"$log_path" 2>&1 &

    PIDS+=("$!")
    RUN_NAMES+=("$baseline")
    LOG_PATHS+=("$log_path")
}

enabled_list=()
[[ "$ENABLE_TEXTGRAD" == "1" ]] && enabled_list+=("textgrad")
[[ "$ENABLE_GEPA" == "1" ]] && enabled_list+=("gepa")
[[ "$ENABLE_REFLEXION" == "1" ]] && enabled_list+=("reflexion")
[[ "$ENABLE_EVOPROMPT" == "1" ]] && enabled_list+=("evoprompt")

if [[ "${#enabled_list[@]}" -eq 0 ]]; then
    echo "ERROR: no baselines enabled. Set at least one of:"
    echo "  ENABLE_TEXTGRAD=1 ENABLE_GEPA=1 ENABLE_REFLEXION=1 ENABLE_EVOPROMPT=1"
    exit 1
fi

reward_mode_count=0
for _rm in $CLWEBBENCH_REWARD_MODES; do
    reward_mode_count=$((reward_mode_count + 1))
done

echo "══════════════════════════════════════════════════════════"
echo "  CLWebBench x 4 baselines x 3 models"
echo "  Eval mode         : direct JSON eval"
echo "  Env               : ${CLWEBBENCH_ENV}"
echo "  Reward modes      : ${CLWEBBENCH_REWARD_MODES}"
echo "  Models            : ${MODEL_1} | ${MODEL_2} | ${MODEL_3}"
echo "  Enabled baselines : ${enabled_list[*]}"
echo "  Log dir           : ${LOG_DIR}"
echo "  Est. outer jobs   : ${#enabled_list[@]}"
echo "  Est. model jobs   : $((${#enabled_list[@]} * 3 * reward_mode_count))"
echo "  Note              : TextGrad/GEPA may add internal eval workers"
echo "══════════════════════════════════════════════════════════"
echo ""

PIDS=()
RUN_NAMES=()
LOG_PATHS=()

if [[ "$ENABLE_TEXTGRAD" == "1" ]]; then
    launch_baseline "textgrad" "textgrad_repro/run_textgrad.sh"
fi
if [[ "$ENABLE_GEPA" == "1" ]]; then
    launch_baseline "gepa" "gepa_repro/run_gepa.sh"
fi
if [[ "$ENABLE_REFLEXION" == "1" ]]; then
    launch_baseline "reflexion" "reflexion_repro/run_reflexion.sh"
fi
if [[ "$ENABLE_EVOPROMPT" == "1" ]]; then
    launch_baseline "evoprompt" "evoprompt_repro/run_evoprompt.sh"
fi

overall_status=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[OK]   ${RUN_NAMES[$i]}"
    else
        echo "[FAIL] ${RUN_NAMES[$i]}  log=${LOG_PATHS[$i]}"
        overall_status=1
    fi
done

echo ""
echo "Finished. Logs are in ${LOG_DIR}"
exit "$overall_status"
