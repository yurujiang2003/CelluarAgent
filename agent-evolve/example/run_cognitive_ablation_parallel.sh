#!/usr/bin/env bash
# run_cognitive_ablation_parallel.sh — Launch cognitive ablations across
# supported benchmarks with bounded parallelism.
#
# Usage:
#   bash example/run_cognitive_ablation_parallel.sh
#   MAX_JOBS=6 bash example/run_cognitive_ablation_parallel.sh
#   BENCHMARKS="ifbench" ABLATIONS="no_swdv no_world_model" \
#     bash example/run_cognitive_ablation_parallel.sh
#   BENCHMARKS="swebench ifbench" ABLATIONS="no_swdv" \
#     bash example/run_cognitive_ablation_parallel.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-ablation_logs/cognitive_${RUN_STAMP}}"
mkdir -p "$LOG_DIR"

BENCHMARKS="${BENCHMARKS:-omni_math seabench}"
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

SEABENCH_EPISODES="${SEABENCH_EPISODES:-100}"
SEABENCH_EVOLVE_EVERY="${SEABENCH_EVOLVE_EVERY:-5}"
SEABENCH_MAX_TURNS="${SEABENCH_MAX_TURNS:-10}"
SEABENCH_EVAL_EPISODES="${SEABENCH_EVAL_EPISODES:-$SEABENCH_EPISODES}"
SEABENCH_EVAL_MAX_TURNS="${SEABENCH_EVAL_MAX_TURNS:-$SEABENCH_MAX_TURNS}"

IFBENCH_EPISODES="${IFBENCH_EPISODES:-100}"
IFBENCH_EVOLVE_EVERY="${IFBENCH_EVOLVE_EVERY:-5}"
IFBENCH_MAX_TURNS="${IFBENCH_MAX_TURNS:-20}"
IFBENCH_EVAL_EPISODES="${IFBENCH_EVAL_EPISODES:-$IFBENCH_EPISODES}"
IFBENCH_EVAL_MAX_TURNS="${IFBENCH_EVAL_MAX_TURNS:-$IFBENCH_MAX_TURNS}"

SWEBENCH_EPISODES="${SWEBENCH_EPISODES:-100}"
SWEBENCH_EVOLVE_EVERY="${SWEBENCH_EVOLVE_EVERY:-5}"
SWEBENCH_MAX_TURNS="${SWEBENCH_MAX_TURNS:-100}"
SWEBENCH_EVAL_EPISODES="${SWEBENCH_EVAL_EPISODES:-$SWEBENCH_EPISODES}"
SWEBENCH_EVAL_MAX_TURNS="${SWEBENCH_EVAL_MAX_TURNS:-$SWEBENCH_MAX_TURNS}"

export OMNI_MATH_SPLIT="${OMNI_MATH_SPLIT:-train}"
export OMNI_MATH_SEED="${OMNI_MATH_SEED:-0}"
export OMNI_MATH_SHUFFLE="${OMNI_MATH_SHUFFLE:-1}"
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" && -d "environment/tasks/omni_math/dataset" ]]; then
    export OMNI_MATH_LOCAL_DATASET="environment/tasks/omni_math/dataset"
fi
if [[ -z "${OMNI_MATH_LOCAL_DATASET:-}" ]]; then
    export OMNI_MATH_DATASET="${OMNI_MATH_DATASET:-KbsdJames/Omni-MATH}"
fi

export SEABENCH_ROOT="${SEABENCH_ROOT:-environment/tasks/SEABench/CLWebBench}"
export SEABENCH_ENV="${SEABENCH_ENV:-shopping}"
export SEABENCH_SPLIT="${SEABENCH_SPLIT:-train}"
export SEABENCH_TASK_ID="${SEABENCH_TASK_ID:-}"
export SEABENCH_SEED="${SEABENCH_SEED:-0}"
export SEABENCH_SHUFFLE="${SEABENCH_SHUFFLE:-1}"
export SEABENCH_REWARD_MODE="${SEABENCH_REWARD_MODE:-binary}"

export IFBENCH_LOCAL_DATASET="${IFBENCH_LOCAL_DATASET:-environment/tasks/ifbench/dataset}"
export IFBENCH_SPLIT="${IFBENCH_SPLIT:-train}"
export IFBENCH_OFFLINE="${IFBENCH_OFFLINE:-1}"

if [[ -z "${SWEBENCH_LOCAL_DATASET:-}" && -f "environment/tasks/swebench/data/train_instances.jsonl" ]]; then
    export SWEBENCH_LOCAL_DATASET="environment/tasks/swebench/data"
fi
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-1}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-train}"
export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"

# Load LLM credentials from .env when the shell does not already export them.
if [[ -f ".env" ]]; then
    _load_env_var() {
        local key="$1"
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
' "$key" 2>/dev/null || true
    }
    [[ -z "${OPENAI_API_KEY:-}" ]] && OPENAI_API_KEY="$(_load_env_var OPENAI_API_KEY)"
    [[ -z "${OPENAI_BASE_URL:-}" ]] && OPENAI_BASE_URL="$(_load_env_var OPENAI_BASE_URL)"
    [[ -z "${MODEL_ID:-}" ]] && MODEL_ID="$(_load_env_var MODEL_ID)"
    [[ -z "${ANTHROPIC_API_KEY:-}" ]] && ANTHROPIC_API_KEY="$(_load_env_var ANTHROPIC_API_KEY)"
    [[ -z "${GEMINI_API_KEY:-}" ]] && GEMINI_API_KEY="$(_load_env_var GEMINI_API_KEY)"
    [[ -z "${GOOGLE_API_KEY:-}" ]] && GOOGLE_API_KEY="$(_load_env_var GOOGLE_API_KEY)"
    unset -f _load_env_var
fi

export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export LLM_STREAM="${LLM_STREAM:-1}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export MODEL_ID="${MODEL_ID:-}"
export OPENROUTER_HTTP_REFERER="${OPENROUTER_HTTP_REFERER:-}"
export OPENROUTER_X_TITLE="${OPENROUTER_X_TITLE:-Cognitive Ablation}"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: OPENAI_API_KEY is required (set env or agent-evolve/.env)."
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
        seabench)
            if [[ -n "${SEABENCH_TASK_ID:-}" ]]; then
                echo "seabench:${SEABENCH_TASK_ID}"
            else
                echo "seabench:${SEABENCH_ENV}"
            fi
            ;;
        ifbench)
            echo "ifbench:${IFBENCH_SPLIT}"
            ;;
        swebench)
            echo "swebench"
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
        seabench) echo "$SEABENCH_EPISODES" ;;
        ifbench) echo "$IFBENCH_EPISODES" ;;
        swebench) echo "$SWEBENCH_EPISODES" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

evolve_every_for() {
    case "$1" in
        omni_math) echo "$OMNI_EVOLVE_EVERY" ;;
        seabench) echo "$SEABENCH_EVOLVE_EVERY" ;;
        ifbench) echo "$IFBENCH_EVOLVE_EVERY" ;;
        swebench) echo "$SWEBENCH_EVOLVE_EVERY" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

max_turns_for() {
    case "$1" in
        omni_math) echo "$OMNI_MAX_TURNS" ;;
        seabench) echo "$SEABENCH_MAX_TURNS" ;;
        ifbench) echo "$IFBENCH_MAX_TURNS" ;;
        swebench) echo "$SWEBENCH_MAX_TURNS" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

eval_episodes_for() {
    case "$1" in
        omni_math) echo "$OMNI_EVAL_EPISODES" ;;
        seabench) echo "$SEABENCH_EVAL_EPISODES" ;;
        ifbench) echo "$IFBENCH_EVAL_EPISODES" ;;
        swebench) echo "$SWEBENCH_EVAL_EPISODES" ;;
        *)
            echo "Unsupported benchmark: $1" >&2
            return 1
            ;;
    esac
}

eval_max_turns_for() {
    case "$1" in
        omni_math) echo "$OMNI_EVAL_MAX_TURNS" ;;
        seabench) echo "$SEABENCH_EVAL_MAX_TURNS" ;;
        ifbench) echo "$IFBENCH_EVAL_MAX_TURNS" ;;
        swebench) echo "$SWEBENCH_EVAL_MAX_TURNS" ;;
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
                elif [[ "$benchmark" == "seabench" && -z "${SEABENCH_TASK_ID:-}" ]]; then
                    SEABENCH_SPLIT=test MODEL_ID="$model" "${eval_cmd[@]}"
                elif [[ "$benchmark" == "ifbench" ]]; then
                    # Split is encoded in the task URI; rebuild eval cmd with test.
                    eval_cmd=(
                        python main.py
                        --eval
                        --task "ifbench:test"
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
                    MODEL_ID="$model" "${eval_cmd[@]}"
                elif [[ "$benchmark" == "swebench" ]]; then
                    SWEBENCH_SPLIT=test MODEL_ID="$model" "${eval_cmd[@]}"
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
echo "  SEABench        : episodes=${SEABENCH_EPISODES}, evolve_every=${SEABENCH_EVOLVE_EVERY}, max_turns=${SEABENCH_MAX_TURNS}"
echo "  CL env/task     : env=${SEABENCH_ENV}, split=${SEABENCH_SPLIT}, task_id=${SEABENCH_TASK_ID:-<none>}, reward=${SEABENCH_REWARD_MODE}"
echo "  CL eval         : episodes=${SEABENCH_EVAL_EPISODES}, split=test, max_turns=${SEABENCH_EVAL_MAX_TURNS}"
echo "  IFBench         : episodes=${IFBENCH_EPISODES}, evolve_every=${IFBENCH_EVOLVE_EVERY}, max_turns=${IFBENCH_MAX_TURNS}"
echo "  IFBench split   : ${IFBENCH_SPLIT} (eval uses test)"
echo "  SWE-Bench       : episodes=${SWEBENCH_EPISODES}, evolve_every=${SWEBENCH_EVOLVE_EVERY}, max_turns=${SWEBENCH_MAX_TURNS}"
echo "  SWE-Bench split : ${SWEBENCH_SPLIT} (eval uses test), offline=${SWEBENCH_OFFLINE}"
echo "  Snapshot glob   : ${SNAPSHOT_GLOB}"
echo "  Skill snapshots : ${SKILLS_SNAPSHOT_ROOT}"
echo "  Logs            : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

for benchmark in $BENCHMARKS; do
    case "$benchmark" in
        omni_math|seabench|ifbench|swebench) ;;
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
