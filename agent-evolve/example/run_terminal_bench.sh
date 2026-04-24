#!/usr/bin/env bash
# run_terminal_bench.sh — Run an evolve experiment on terminal-bench.
#
# Prerequisites:
#   - Docker (with docker compose) must be installed and running
#   - Prepare the v0.1.1 dataset first:
#       python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py
#
# Usage:
#   bash example/run_terminal_bench.sh
#   TB_TASK_ID=hello-world EPISODES=1 EVOLVE_EVERY=1 MAX_TURNS=20 bash example/run_terminal_bench.sh
#   TB_SUBSET=core-v0.1.1 bash example/run_terminal_bench.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Experiment parameters ────────────────────────────────────────────────────
EXPERIMENT="${EXPERIMENT:-terminal_bench_$(date +%Y%m%d_%H%M%S)}"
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

# Dataset split (train|test) — env.py::_load_dataset reads this.
export TB_SPLIT="${TB_SPLIT:-train}"
if [[ "${TB_SPLIT}" != "train" && "${TB_SPLIT}" != "test" ]]; then
  echo "ERROR: TB_SPLIT must be 'train' or 'test', got '${TB_SPLIT}'"
  exit 2
fi

# ─── Local dataset auto-detection ─────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/terminal_bench/data"
if [[ -z "${TB_LOCAL_DATASET:-}" ]] && [[ -f "${LOCAL_DATA_DIR}/${TB_SPLIT}_instances.jsonl" ]]; then
  export TB_LOCAL_DATASET="${LOCAL_DATA_DIR}"
  echo "Auto-detected local terminal-bench dataset at ${LOCAL_DATA_DIR}"
fi

if [[ ! -f "${TB_LOCAL_DATASET:-${LOCAL_DATA_DIR}}/${TB_SPLIT}_instances.jsonl" ]]; then
  echo "ERROR: terminal-bench split '${TB_SPLIT}' not prepared."
  echo "  Run: python environment/tasks/terminal_bench/scripts/prepare_tb_dataset.py"
  exit 1
fi

# ─── Terminal-Bench-specific knobs ───────────────────────────────────────────
export TB_SUBSET="${TB_SUBSET:-core-v0.1.1}"
export TB_TASK_ID="${TB_TASK_ID:-}"
export TB_TIMEOUT="${TB_TIMEOUT:-60}"
export TB_BUILD_TIMEOUT="${TB_BUILD_TIMEOUT:-600}"

TASK_ARG="terminal_bench"
if [[ -n "${TB_TASK_ID}" ]]; then
  TASK_ARG="terminal_bench:${TB_TASK_ID}"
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
echo "  Experiment        : $EXPERIMENT"
echo "  Task              : $TASK_ARG"
if [[ -n "$EVAL" ]]; then
  if [[ -n "$SKILLS_DIR" ]]; then
    echo "  Mode              : eval (frozen, preload learned)"
  else
    echo "  Mode              : eval (frozen, no preload — no SKILLS_DIR)"
  fi
else
  echo "  Mode              : evolve"
fi
echo "  Episodes          : $EPISODES"
[[ -z "$EVAL" ]] && echo "  Evolve every      : $EVOLVE_EVERY"
echo "  Max turns         : $MAX_TURNS"
echo "  LLM provider      : ${LLM_PROVIDER}"
[[ -n "${MODEL_ID:-}" ]] && echo "  Model ID          : ${MODEL_ID}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  echo "  OpenAI base URL   : ${OPENAI_BASE_URL}"
else
  echo "  OpenAI base URL   : (unset — default api.openai.com)"
fi
echo "  ── Terminal-Bench ──"
echo "  Subset            : ${TB_SUBSET}"
echo "  Split             : ${TB_SPLIT}"
[[ -n "${TB_TASK_ID}" ]] && echo "  Pinned task_id    : ${TB_TASK_ID}"
echo "  Local dataset     : ${TB_LOCAL_DATASET}"
echo "  Exec timeout      : ${TB_TIMEOUT}s"
echo "  Build timeout     : ${TB_BUILD_TIMEOUT}s"
[[ -n "${SKILLS_DIR}" ]] && echo "  Skills dir        : ${SKILLS_DIR}"
[[ -z "$EVAL" && -n "${SNAPSHOT_SKILLS_DIR}" ]] && echo "  Snapshot to       : ${SNAPSHOT_SKILLS_DIR}"
echo "══════════════════════════════════════════════════════════"
echo ""

"${CMD[@]}"
