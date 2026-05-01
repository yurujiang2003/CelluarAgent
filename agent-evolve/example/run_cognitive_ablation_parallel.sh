#!/usr/bin/env bash
# run_cognitive_ablation_parallel.sh — Launch cognitive ablations for
# Omni-MATH and CLWebBench across 3 models with bounded parallelism.
#
# Usage:
#   bash example/run_cognitive_ablation_parallel.sh
#   MAX_JOBS=6 bash example/run_cognitive_ablation_parallel.sh
#   BENCHMARKS="omni_math" ABLATIONS="no_swdv no_world_model" \
#     bash example/run_cognitive_ablation_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-ablation_logs/cognitive_${RUN_STAMP}}"
mkdir -p "$LOG_DIR"

BENCHMARKS="${BENCHMARKS:-omni_math clwebbench}"
ABLATIONS="${ABLATIONS:-no_swdv no_sense no_world_model no_value no_decide}"
MAX_JOBS="${MAX_JOBS:-30}"
PARALLEL_EPISODES="${PARALLEL_EPISODES:-1}"
EVAL_PARALLEL_EPISODES="${EVAL_PARALLEL_EPISODES:-$PARALLEL_EPISODES}"
RUN_EVAL="${RUN_EVAL:-1}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"
SKILLS_SNAPSHOT_ROOT="${SKILLS_SNAPSHOT_ROOT:-ablation_skills/${RUN_STAMP}}"
SNAPSHOT_GLOB="${SNAPSHOT_GLOB:-*}"

OMNI_EPISODES="${OMNI_EPISODES:-100}"
OMNI_EVOLVE_EVERY="${OMNI_EVOLVE_EVERY:-5}"
OMNI_MAX_TURNS="${OMNI_MAX_TURNS:-20}"
OMNI_EVAL_EPISODES="${OMNI_EVAL_EPISODES:-$OMNI_EPISODES}"
OMNI_EVAL_MAX_TURNS="${OMNI_EVAL_MAX_TURNS:-$OMNI_MAX_TURNS}"

CLWEBBENCH_EPISODES="${CLWEBBENCH_EPISODES:-100}"
CLWEBBENCH_EVOLVE_EVERY="${CLWEBBENCH_EVOLVE_EVERY:-5}"
CLWEBBENCH_MAX_TURNS="${CLWEBBENCH_MAX_TURNS:-10}"
CLWEBBENCH_EVAL_EPISODES="${CLWEBBENCH_EVAL_EPISODES:-$CLWEBBENCH_EPISODES}"
CLWEBBENCH_EVAL_MAX_TURNS="${CLWEBBENCH_EVAL_MAX_TURNS:-$CLWEBBENCH_MAX_TURNS}"

export OMNI_MATH_SPLIT="${OMNI_MATH_SPLIT:-train}"
export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" && -d "environment/tasks/omni_math/dataset" ]]; then
    export OMNI_MATH_LOCAL_DATASET="environment/tasks/omni_math/dataset"
fi
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" ]]; then
    export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
fi

export CLWEBBENCH_ROOT="${CLWEBBENCH_ROOT:-environment/tasks/clwebbench/CLWebBench}"
export CLWEBBENCH_ENV="${CLWEBBENCH_ENV:-shopping}"
export CLWEBBENCH_SPLIT="${CLWEBBENCH_SPLIT:-train}"
export CLWEBBENCH_TASK_ID="${CLWEBBENCH_TASK_ID:-}"
export CLWEBBENCH_SEED="${CLWEBBENCH_SEED:-0}"
export CLWEBBENCH_SHUFFLE="${CLWEBBENCH_SHUFFLE:-1}"
export CLWEBBENCH_REWARD_MODE="${CLWEBBENCH_REWARD_MODE:-binary}"

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export LLM_STREAM="${LLM_STREAM:-1}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENROUTER_HTTP_REFERER="${OPENROUTER_HTTP_REFERER:-}"
export OPENROUTER_X_TITLE="${OPENROUTER_X_TITLE:-CelluarAgent Cognitive Ablation}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is required."
    exit 1
fi

if ! [[ "$MAX_JOBS" =~ ^[0-9]+$ ]] || [[ "$MAX_JOBS" -le 0 ]]; then
    echo "ERROR: MAX_JOBS must be a positive integer."
    exit 1
fi

if ! [[ "$PARALLEL_EPISODES" =~ ^[0-9]+$ ]] || [[ "$PARALLEL_EPISODES" -le 0 ]]; then
    echo "ERROR: PARALLEL_EPISODES must be a positive integer."
    exit 1
fi

if ! [[ "$EVAL_PARALLEL_EPISODES" =~ ^[0-9]+$ ]] || [[ "$EVAL_PARALLEL_EPISODES" -le 0 ]]; then
    echo "ERROR: EVAL_PARALLEL_EPISODES must be a positive integer."
    exit 1
fi

MODELS=(
    "${MODEL_1:-qwen/qwen3-30b-a3b-instruct-2507}"
    "${MODEL_2:-deepseek/deepseek-v3.2}"
    "${MODEL_3:-z-ai/glm-5.1}"
)

sanitize_tag() {
    printf '%s' "$1" | tr '/:,' '____'
}

task_for() {
    case "$1" in
        omni_math)
            echo "omni_math"
            ;;
        clwebbench)
            if [[ -n "${CLWEBBENCH_TASK_ID:-}" ]]; then
                echo "clwebbench:${CLWEBBENCH_TASK_ID}"
            else
                echo "clwebbench:${CLWEBBENCH_ENV}"
            fi
            ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

episodes_for() {
    case "$1" in
        omni_math) echo "$OMNI_EPISODES" ;;
        clwebbench) echo "$CLWEBBENCH_EPISODES" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

evolve_every_for() {
    case "$1" in
        omni_math) echo "$OMNI_EVOLVE_EVERY" ;;
        clwebbench) echo "$CLWEBBENCH_EVOLVE_EVERY" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

max_turns_for() {
    case "$1" in
        omni_math) echo "$OMNI_MAX_TURNS" ;;
        clwebbench) echo "$CLWEBBENCH_MAX_TURNS" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

eval_episodes_for() {
    case "$1" in
        omni_math) echo "$OMNI_EVAL_EPISODES" ;;
        clwebbench) echo "$CLWEBBENCH_EVAL_EPISODES" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

eval_max_turns_for() {
    case "$1" in
        omni_math) echo "$OMNI_EVAL_MAX_TURNS" ;;
        clwebbench) echo "$CLWEBBENCH_EVAL_MAX_TURNS" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

ablation_mode_for() {
    case "$1" in
        no_swdv) echo "no_swdv" ;;
        no_sense|no_world_model|no_value|no_decide) echo "swdv_partial" ;;
        *)
            echo "Unsupported ablation: $1" >&2
            return 1
            ;;
    esac
}

ablation_organs_for() {
    case "$1" in
        no_swdv) echo "" ;;
        no_sense) echo "world_model,decide,value" ;;
        no_world_model) echo "sense,decide,value" ;;
        no_value) echo "sense,world_model,decide" ;;
        no_decide) echo "sense,world_model,value" ;;
        *)
            echo "Unsupported ablation: $1" >&2
            return 1
            ;;
    esac
}

throttle_jobs() {
    while true; do
        local running
        running="$(jobs -pr | wc -l | tr -d ' ')"
        if [[ -z "$running" ]] || [[ "$running" -lt "$MAX_JOBS" ]]; then
            break
        fi
        sleep 2
    done
}

launch_one() {
    local benchmark="$1"
    local ablation="$2"
    local model="$3"
    local task_arg mode organs episodes evolve_every max_turns
    local eval_episodes eval_max_turns train_run_name
    local model_tag log_path skills_snapshot_dir train_skill_files_root
    local snapshot_path snapshot_name eval_run_name
    local -a train_cmd eval_cmd snapshot_paths matched_snapshots

    task_arg="$(task_for "$benchmark")"
    mode="$(ablation_mode_for "$ablation")"
    organs="$(ablation_organs_for "$ablation")"
    episodes="$(episodes_for "$benchmark")"
    evolve_every="$(evolve_every_for "$benchmark")"
    max_turns="$(max_turns_for "$benchmark")"
    eval_episodes="$(eval_episodes_for "$benchmark")"
    eval_max_turns="$(eval_max_turns_for "$benchmark")"

    model_tag="$(sanitize_tag "$model")"
    train_run_name="${benchmark}_${ablation}_${model_tag}_${RUN_STAMP}"
    log_path="${LOG_DIR}/${train_run_name}.log"
    skills_snapshot_dir="${SKILLS_SNAPSHOT_ROOT}/${train_run_name}"
    train_skill_files_root="monitor/raw_logs/${train_run_name}/skill_files"

    train_cmd=(
        python main.py
        --evolve
        --task "$task_arg"
        --episodes "$episodes"
        --evolve-every "$evolve_every"
        --max-turns "$max_turns"
        --experiment "$train_run_name"
        --cognitive-mode "$mode"
        --snapshot-skills-dir "$skills_snapshot_dir"
    )

    if [[ -n "$organs" ]]; then
        train_cmd+=(--enabled-organs "$organs")
    fi

    if [[ "$PARALLEL_EPISODES" -gt 1 ]]; then
        train_cmd+=(--parallel-episodes "$PARALLEL_EPISODES")
    fi

    if [[ -n "$SAVE_MESSAGES" ]]; then
        train_cmd+=(--save-messages)
    fi

    echo "Launching ${benchmark} / ${ablation} / ${model}"
    echo "  train    : ${train_run_name}"
    if [[ -n "$RUN_EVAL" && "$RUN_EVAL" != "0" && "$RUN_EVAL" != "false" && "$RUN_EVAL" != "False" ]]; then
        echo "  eval     : snapshots under ${train_skill_files_root} (${SNAPSHOT_GLOB})"
    fi
    echo "  final    : ${skills_snapshot_dir}"
    echo "  log      : ${log_path}"

    throttle_jobs

    (
        echo "===== TRAIN: ${train_run_name} ====="
        MODEL_ID="$model" \
        "${train_cmd[@]}"

        if [[ -n "$RUN_EVAL" && "$RUN_EVAL" != "0" && "$RUN_EVAL" != "false" && "$RUN_EVAL" != "False" ]]; then
            if [[ ! -d "$train_skill_files_root" ]]; then
                echo "ERROR: expected skill_files root not found: $train_skill_files_root"
                exit 1
            fi

            shopt -s nullglob
            snapshot_paths=("$train_skill_files_root"/$SNAPSHOT_GLOB)
            shopt -u nullglob

            matched_snapshots=()
            for snapshot_path in "${snapshot_paths[@]}"; do
                [[ -d "$snapshot_path" ]] && matched_snapshots+=("$snapshot_path")
            done

            if [[ ${#matched_snapshots[@]} -eq 0 ]]; then
                echo "ERROR: no snapshot directories matched: ${train_skill_files_root}/${SNAPSHOT_GLOB}"
                exit 1
            fi

            echo ""
            echo "===== EVAL SNAPSHOTS: ${train_run_name} ====="
            echo "snapshot_root : ${train_skill_files_root}"
            echo "matched       : ${#matched_snapshots[@]}"

            for snapshot_path in "${matched_snapshots[@]}"; do
                snapshot_name="$(basename "$snapshot_path")"
                eval_run_name="${train_run_name}_eval_${snapshot_name}"
                eval_cmd=(
                    python main.py
                    --eval
                    --task "$task_arg"
                    --episodes "$eval_episodes"
                    --max-turns "$eval_max_turns"
                    --experiment "$eval_run_name"
                    --skills-dir "$snapshot_path"
                    --cognitive-mode "$mode"
                )

                if [[ -n "$organs" ]]; then
                    eval_cmd+=(--enabled-organs "$organs")
                fi

                if [[ "$EVAL_PARALLEL_EPISODES" -gt 1 ]]; then
                    eval_cmd+=(--parallel-episodes "$EVAL_PARALLEL_EPISODES")
                fi

                echo ""
                echo "===== EVAL: ${eval_run_name} ====="
                echo "snapshot  : ${snapshot_path}"

                if [[ "$benchmark" == "omni_math" ]]; then
                    OMNI_MATH_SPLIT=test MODEL_ID="$model" "${eval_cmd[@]}"
                elif [[ "$benchmark" == "clwebbench" && -z "${CLWEBBENCH_TASK_ID:-}" ]]; then
                    CLWEBBENCH_SPLIT=test MODEL_ID="$model" "${eval_cmd[@]}"
                else
                    MODEL_ID="$model" "${eval_cmd[@]}"
                fi
            done
        fi
    ) >"$log_path" 2>&1 &

    PIDS+=("$!")
    RUN_NAMES+=("$train_run_name")
    LOG_PATHS+=("$log_path")
}

PIDS=()
RUN_NAMES=()
LOG_PATHS=()

echo "══════════════════════════════════════════════════════════"
echo "  Experiment type : cognitive ablation"
echo "  Benchmarks      : ${BENCHMARKS}"
echo "  Ablations       : ${ABLATIONS}"
echo "  Models          : ${MODELS[*]}"
echo "  Max jobs        : ${MAX_JOBS}"
echo "  Train parallel  : ${PARALLEL_EPISODES}"
echo "  Run eval        : ${RUN_EVAL}"
echo "  Eval parallel   : ${EVAL_PARALLEL_EPISODES}"
echo "  Omni-MATH       : episodes=${OMNI_EPISODES}, evolve_every=${OMNI_EVOLVE_EVERY}, max_turns=${OMNI_MAX_TURNS}"
echo "  Omni split      : ${OMNI_MATH_SPLIT}"
echo "  Omni eval       : episodes=${OMNI_EVAL_EPISODES}, split=test, max_turns=${OMNI_EVAL_MAX_TURNS}"
echo "  CLWebBench      : episodes=${CLWEBBENCH_EPISODES}, evolve_every=${CLWEBBENCH_EVOLVE_EVERY}, max_turns=${CLWEBBENCH_MAX_TURNS}"
echo "  CL env/task     : env=${CLWEBBENCH_ENV}, split=${CLWEBBENCH_SPLIT}, task_id=${CLWEBBENCH_TASK_ID:-<none>}, reward=${CLWEBBENCH_REWARD_MODE}"
echo "  CL eval         : episodes=${CLWEBBENCH_EVAL_EPISODES}, split=test, max_turns=${CLWEBBENCH_EVAL_MAX_TURNS}"
echo "  Snapshot glob   : ${SNAPSHOT_GLOB}"
echo "  Skill snapshots : ${SKILLS_SNAPSHOT_ROOT}"
echo "  Logs            : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

for benchmark in $BENCHMARKS; do
    case "$benchmark" in
        omni_math|clwebbench) ;;
        *)
            echo "ERROR: Unsupported benchmark in BENCHMARKS: $benchmark"
            exit 1
            ;;
    esac
    for ablation in $ABLATIONS; do
        case "$ablation" in
            no_swdv|no_sense|no_world_model|no_value|no_decide) ;;
            *)
                echo "ERROR: Unsupported ablation in ABLATIONS: $ablation"
                exit 1
                ;;
        esac
        for model in "${MODELS[@]}"; do
            [[ -z "$model" ]] && continue
            launch_one "$benchmark" "$ablation" "$model"
        done
    done
done

status=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "[OK]   ${RUN_NAMES[$i]}"
    else
        echo "[FAIL] ${RUN_NAMES[$i]}  log=${LOG_PATHS[$i]}"
        status=1
    fi
done

echo ""
echo "Finished. Logs are in ${LOG_DIR}"
exit "$status"
