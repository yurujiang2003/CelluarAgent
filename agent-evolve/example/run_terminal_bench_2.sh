#!/usr/bin/env bash
# run_terminal_bench_2.sh — Run an evolve experiment on terminal-bench-2.
#
# Prerequisites:
#   - Docker (with `docker run`/`docker exec`) installed and running.
#     TB-2 uses prebuilt Docker Hub images (Docker Hub prebuilt images) — no
#     local docker-compose, no per-task build.
#   - Prepare the dataset first:
#       python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py
#
# Usage:
#   bash example/run_terminal_bench_2.sh
#   TB2_TASK_ID=fix-git EPISODES=1 EVOLVE_EVERY=1 MAX_TURNS=40 bash example/run_terminal_bench_2.sh
#   EVAL=1 SKILLS_DIR=experiments/run42/skills bash example/run_terminal_bench_2.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters ────────────────────────────────────────────────────
EXPERIMENT="${EXPERIMENT:-terminal_bench_2_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-8}"
EVOLVE_EVERY="${EVOLVE_EVERY:-4}"
MAX_TURNS="${MAX_TURNS:-60}"
SAVE_MESSAGES="${SAVE_MESSAGES:-}"
RESUME="${RESUME:-}"
SKILLS_DIR="${SKILLS_DIR:-}"
SNAPSHOT_SKILLS_DIR="${SNAPSHOT_SKILLS_DIR:-}"
# EVAL: any non-empty value routes to main.py::eval_run (frozen skills,
# no reflection/evolution). To disable, leave unset or empty — `EVAL=0` /
# `EVAL=false` still counts as set and triggers eval mode.
# When SKILLS_DIR is also set, learned skills from that dir are preloaded
# into the system prompt; without SKILLS_DIR, eval_run skips the preload.
EVAL="${EVAL:-}"

# Dataset split (train|test|full) — env.py reads TB2_SPLIT.
# Default 'test' matches cross-distribution protocol: TB-2 is held-out eval pool
# (paired with TB-1 as train pool). For paper-original split, set TB2_SPLIT=train.
export TB2_SPLIT="${TB2_SPLIT:-test}"
if [[ "${TB2_SPLIT}" != "train" && "${TB2_SPLIT}" != "test" && "${TB2_SPLIT}" != "full" ]]; then
  echo "ERROR: TB2_SPLIT must be one of 'train', 'test', or 'full' — got '${TB2_SPLIT}'"
  exit 2
fi

# ─── Local dataset auto-detection ─────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/terminal_bench_2/data"
TB2_DATA_DIR="${TB2_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"

if [[ -z "${TB2_LOCAL_DATASET:-}" ]]; then
  if [[ "${TB2_SPLIT}" == "full" ]]; then
    if [[ -f "${LOCAL_DATA_DIR}/train_instances.jsonl" && -f "${LOCAL_DATA_DIR}/test_instances.jsonl" ]]; then
      export TB2_LOCAL_DATASET="${LOCAL_DATA_DIR}"
      echo "Auto-detected local terminal-bench-2 dataset at ${LOCAL_DATA_DIR}"
    fi
  elif [[ -f "${LOCAL_DATA_DIR}/${TB2_SPLIT}_instances.jsonl" ]]; then
    export TB2_LOCAL_DATASET="${LOCAL_DATA_DIR}"
    echo "Auto-detected local terminal-bench-2 dataset at ${LOCAL_DATA_DIR}"
  fi
fi

TB2_DATA_DIR="${TB2_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"

if [[ "${TB2_SPLIT}" == "full" ]]; then
  if [[ ! -f "${TB2_DATA_DIR}/train_instances.jsonl" || ! -f "${TB2_DATA_DIR}/test_instances.jsonl" ]]; then
    echo "ERROR: terminal-bench-2 'full' split requires both train and test JSONL files in ${TB2_DATA_DIR}."
    echo "  Run: python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py"
    exit 1
  fi
elif [[ ! -f "${TB2_DATA_DIR}/${TB2_SPLIT}_instances.jsonl" ]]; then
  echo "ERROR: terminal-bench-2 split '${TB2_SPLIT}' not prepared."
  echo "  Run: python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py"
  exit 1
fi

# ─── Terminal-Bench-2-specific knobs ─────────────────────────────────────────
export TB2_TASK_ID="${TB2_TASK_ID:-}"
export TB2_TIMEOUT="${TB2_TIMEOUT:-60}"
export TB2_BUILD_TIMEOUT="${TB2_BUILD_TIMEOUT:-600}"

TASK_ARG="terminal_bench_2"
if [[ -n "${TB2_TASK_ID}" ]]; then
  TASK_ARG="terminal_bench_2:${TB2_TASK_ID}"
fi

# ─── LLM provider ────────────────────────────────────────────────────────────
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"
export MODEL_ID="${MODEL_ID:-}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  export OPENAI_BASE_URL
else
  unset OPENAI_BASE_URL 2>/dev/null || true
fi
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-}"

# ─── Build command ────────────────────────────────────────────────────────────
if [[ -n "$EVAL" ]]; then
    CMD=(
        python main.py
        --eval
        --experiment "$EXPERIMENT"
        --task "$TASK_ARG"
        --episodes "$EPISODES"
        --max-turns "$MAX_TURNS"
    )
else
    CMD=(
        python main.py
        --evolve
        --experiment "$EXPERIMENT"
        --task "$TASK_ARG"
        --episodes "$EPISODES"
        --evolve-every "$EVOLVE_EVERY"
        --max-turns "$MAX_TURNS"
    )
fi

# --skills-dir is shared across both modes (eval reads it, evolve reads+writes).
if [[ -n "$SKILLS_DIR" ]]; then
    CMD+=(--skills-dir "$SKILLS_DIR")
fi

# Flags below only apply to --evolve; eval_run() ignores them by construction.
if [[ -z "$EVAL" ]]; then
    if [[ -n "$SAVE_MESSAGES" ]]; then
        CMD+=(--save-messages)
    fi

    if [[ -n "$RESUME" ]]; then
        CMD+=(--resume)
    fi

    if [[ -n "$SNAPSHOT_SKILLS_DIR" ]]; then
        CMD+=(--snapshot-skills-dir "$SNAPSHOT_SKILLS_DIR")
    fi
fi

echo "══════════════════════════════════════════════════════════"
echo "  Experiment        : ${EXPERIMENT}"
echo "  Task              : ${TASK_ARG}"
if [[ -n "$EVAL" ]]; then
  if [[ -n "$SKILLS_DIR" ]]; then
    echo "  Mode              : eval (frozen, preload learned)"
  else
    echo "  Mode              : eval (frozen, no preload — no SKILLS_DIR)"
  fi
else
  echo "  Mode              : evolve"
fi
echo "  Episodes          : ${EPISODES}"
[[ -z "$EVAL" ]] && echo "  Evolve every      : ${EVOLVE_EVERY}"
echo "  Max turns         : ${MAX_TURNS}"
echo "  LLM provider      : ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID          : ${MODEL_ID}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  echo "  OpenAI base URL   : ${OPENAI_BASE_URL}"
else
  echo "  OpenAI base URL   : (unset — default api.openai.com)"
fi
echo "  ── Terminal-Bench-2 ──"
echo "  Subset            : terminal-bench-2"
echo "  Split             : ${TB2_SPLIT}"
[[ -n "${TB2_TASK_ID}" ]] && echo "  Pinned task_id    : ${TB2_TASK_ID}"
echo "  Local dataset     : ${TB2_DATA_DIR}"
echo "  Exec timeout      : ${TB2_TIMEOUT}s"
echo "  Build timeout     : ${TB2_BUILD_TIMEOUT}s"
echo "  Image source      : prebuilt Docker Hub (Docker Hub prebuilt images) — pulled on first reset"
[[ -n "${SKILLS_DIR}" ]] && echo "  Skills dir        : ${SKILLS_DIR}"
[[ -z "$EVAL" && -n "${SNAPSHOT_SKILLS_DIR}" ]] && echo "  Snapshot to       : ${SNAPSHOT_SKILLS_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
