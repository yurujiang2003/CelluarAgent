#!/usr/bin/env bash
# example/ood/_common.sh — Shared helpers for the three OOD eval scripts.
#
# Sourced by:
#   example/ood/run_ifeval_eval.sh
#   example/ood/run_alpaca_eval_eval.sh
#   example/ood/run_alpaca_eval2_eval.sh
#
# Provides:
#   * proxy env normalization
#   * MODEL_ID auto-load from .env
#   * common run-name slug
#   * the two-stage runner ``ood_run_two_stages``:
#       1. Static model (no skills)             — toggled by RUN_STATIC=1|0
#       2. Skill checkpoint (--skills-dir DIR)  — toggled by RUN_CHECKPOINT=1|0
#       Both stages run by default; either can be skipped via env vars.
#   * a final summary collator that reads each stage's
#     ``eval_summary.json`` (written by main.py --eval) and prints a
#     unified comparison line.
#
# All paths are resolved relative to the agent-evolve repo root, which
# the caller MUST cd into before sourcing.

set -euo pipefail

# ─── Proxy normalization (httpx requires scheme) ──────────────────────────────
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# ─── MODEL_ID from .env when not already set ─────────────────────────────────
if [[ -z "${MODEL_ID:-}" && -f ".env" ]]; then
  _env_model_id=$(python3 -c '
from pathlib import Path
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("MODEL_ID="):
        print(line.split("=", 1)[1].strip().strip("\"").strip("'"'"'"))
        break
' 2>/dev/null || true)
  [[ -n "$_env_model_id" ]] && MODEL_ID="$_env_model_id"
fi
export MODEL_ID="${MODEL_ID:-}"

# Slug helper: the model id often has slashes / colons that pollute
# directory names. Strip them down to a safe ASCII slug for run dirs.
ood_model_slug() {
  python3 -c 'import re,sys; print(re.sub(r"[^A-Za-z0-9._-]+", "_", sys.argv[1] or "default").strip("_") or "default")' "${1:-default}"
}

# ─── LLM provider envs (passed through unchanged) ────────────────────────────
ood_export_llm_envs() {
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
}

# Print one section header with timestamp.
ood_section() {
  echo ""
  echo "──────────────────────────────────────────────────────────"
  echo "  $1"
  echo "──────────────────────────────────────────────────────────"
}

# Print one config line with consistent column alignment.
ood_kv() {
  printf "  %-22s : %s\n" "$1" "$2"
}

# ─── The two-stage runner ────────────────────────────────────────────────────
#
# Required env vars (caller's contract):
#   OOD_BENCHMARK    - "ifeval" | "alpaca_eval" | "alpaca_eval_2"
#   OOD_TASK_URI     - the --task value, e.g. "ifeval:test"
#   OOD_EPISODES     - episode count (= test set size)
#   OOD_PARALLEL     - parallel workers (default: 100)
#   OOD_MAX_TURNS    - max tool turns per episode
#   OOD_RUN_GROUP    - top-level run identifier (already model-slugged)
#
# Optional overrides:
#   RUN_STATIC=1|0          (default 1)  — run the static-model stage
#   RUN_CHECKPOINT=1|0      (default 1)  — run the skill-checkpoint stage
#   CHECKPOINT_DIR=<path>               — skills directory for stage 2
#                                         (REQUIRED when RUN_CHECKPOINT=1)
#   STATIC_LABEL=<str>      (default "static") — sub-experiment slug for stage 1
#   CHECKPOINT_LABEL=<str>  (default basename of CHECKPOINT_DIR) — slug for stage 2
#   RESUME=1|0              (default 1)  — pass --resume to main.py
#   DRY_RUN=1                            — print commands without running
#
# Side effects:
#   Creates monitor/raw_logs/${OOD_RUN_GROUP}__${LABEL}/eval_summary.json
#   for each stage that ran, then writes a combined summary at
#   monitor/raw_logs/${OOD_RUN_GROUP}/ood_eval_summary.{json,csv}.

ood_run_two_stages() {
  : "${OOD_BENCHMARK:?missing OOD_BENCHMARK}"
  : "${OOD_TASK_URI:?missing OOD_TASK_URI}"
  : "${OOD_EPISODES:?missing OOD_EPISODES}"
  : "${OOD_RUN_GROUP:?missing OOD_RUN_GROUP}"

  local parallel="${OOD_PARALLEL:-100}"
  local max_turns="${OOD_MAX_TURNS:-20}"
  local run_static="${RUN_STATIC:-1}"
  local run_checkpoint="${RUN_CHECKPOINT:-1}"
  local checkpoint_dir="${CHECKPOINT_DIR:-}"
  local static_label="${STATIC_LABEL:-static}"
  local checkpoint_label="${CHECKPOINT_LABEL:-}"
  local resume="${RESUME:-1}"
  local dry_run="${DRY_RUN:-}"

  if [[ "$run_static" == "0" && "$run_checkpoint" == "0" ]]; then
    echo "ERROR: both stages disabled (RUN_STATIC=0, RUN_CHECKPOINT=0); nothing to run." >&2
    return 1
  fi

  if [[ "$run_checkpoint" != "0" ]]; then
    if [[ -z "$checkpoint_dir" ]]; then
      echo "ERROR: RUN_CHECKPOINT=1 but CHECKPOINT_DIR is unset." >&2
      echo "  Set CHECKPOINT_DIR to the skill checkpoint directory, OR" >&2
      echo "  set RUN_CHECKPOINT=0 to skip the skill stage." >&2
      return 1
    fi
    if [[ ! -d "$checkpoint_dir" ]]; then
      echo "ERROR: CHECKPOINT_DIR not found: $checkpoint_dir" >&2
      return 1
    fi
    if [[ -z "$checkpoint_label" ]]; then
      checkpoint_label="ckpt_$(basename "$checkpoint_dir")"
    fi
  fi

  local resume_flag=()
  [[ "$resume" != "0" ]] && resume_flag=(--resume)

  local summary_dir="monitor/raw_logs/${OOD_RUN_GROUP}"
  mkdir -p "$summary_dir"

  local ran_labels=()

  # ── Stage 1 — static model ───────────────────────────────────────────────
  if [[ "$run_static" != "0" ]]; then
    local exp="${OOD_RUN_GROUP}__${static_label}"
    local summary="monitor/raw_logs/${exp}/eval_summary.json"
    if [[ "$resume" != "0" && -f "$summary" ]]; then
      ood_section "Stage 1/2 — static model: SKIP (existing summary at $summary)"
    else
      ood_section "Stage 1/2 — static model (no skills)  experiment=${exp}"
      # IMPORTANT: when ``--skills-dir`` is omitted, ``AgentLoop.__init__``
      # silently falls back to ``SkillLoader()`` with the default
      # ``agent-evolve/skills/`` path. That path is gitignored but is
      # the same directory the EVOLVE training loop writes to, so it
      # routinely contains stale ``learned/*`` files from previous
      # runs which would then leak into the system prompt and turn
      # this "static" stage into a contaminated baseline.
      #
      # Mirror the convention used by the five baseline runners
      # (fewshots / textgrad / evoprompt / gepa / reflexion) and
      # explicitly point ``--skills-dir`` at a freshly-created empty
      # directory so the loader sees zero skills. ``mkdir -p`` is
      # idempotent across resumed runs; we keep the dir under the
      # experiment's monitor path so it gets cleaned up when the
      # experiment dir is wiped.
      local empty_skills_dir="monitor/raw_logs/${exp}/_empty_skills"
      mkdir -p "$empty_skills_dir"
      local cmd=(
        python main.py
        --eval
        --experiment "$exp"
        --task "$OOD_TASK_URI"
        --episodes "$OOD_EPISODES"
        --max-turns "$max_turns"
        --parallel-episodes "$parallel"
        --skills-dir "$empty_skills_dir"
      )
      if [[ "${#resume_flag[@]}" -gt 0 ]]; then
        cmd+=("${resume_flag[@]}")
      fi
      if [[ -n "$dry_run" ]]; then
        printf '  DRY_RUN command:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
      else
        "${cmd[@]}"
      fi
    fi
    ran_labels+=("$static_label")
  fi

  # ── Stage 2 — skill checkpoint ───────────────────────────────────────────
  if [[ "$run_checkpoint" != "0" ]]; then
    local exp="${OOD_RUN_GROUP}__${checkpoint_label}"
    local summary="monitor/raw_logs/${exp}/eval_summary.json"
    if [[ "$resume" != "0" && -f "$summary" ]]; then
      ood_section "Stage 2/2 — skill checkpoint: SKIP (existing summary at $summary)"
    else
      ood_section "Stage 2/2 — skill checkpoint  experiment=${exp}"
      ood_kv "Skills dir" "$checkpoint_dir"
      local cmd=(
        python main.py
        --eval
        --experiment "$exp"
        --task "$OOD_TASK_URI"
        --episodes "$OOD_EPISODES"
        --max-turns "$max_turns"
        --parallel-episodes "$parallel"
        --skills-dir "$checkpoint_dir"
      )
      if [[ "${#resume_flag[@]}" -gt 0 ]]; then
        cmd+=("${resume_flag[@]}")
      fi
      if [[ -n "$dry_run" ]]; then
        printf '  DRY_RUN command:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
      else
        "${cmd[@]}"
      fi
    fi
    ran_labels+=("$checkpoint_label")
  fi

  if [[ -n "$dry_run" ]]; then
    echo ""
    echo "DRY_RUN=1 set; no evaluations were launched."
    return 0
  fi

  # ── Combined summary ─────────────────────────────────────────────────────
  ood_section "Combined summary"
  python3 - "$OOD_RUN_GROUP" "$OOD_BENCHMARK" "${ran_labels[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

run_group = sys.argv[1]
benchmark = sys.argv[2]
labels = sys.argv[3:]

summary_dir = Path("monitor/raw_logs") / run_group
summary_dir.mkdir(parents=True, exist_ok=True)
summary_json = summary_dir / "ood_eval_summary.json"
summary_csv = summary_dir / "ood_eval_summary.csv"

rows = []
for label in labels:
    exp = f"{run_group}__{label}"
    path = Path("monitor/raw_logs") / exp / "eval_summary.json"
    if not path.exists():
        rows.append({
            "stage": label,
            "eval_experiment": exp,
            "status": "missing",
            "episodes": 0,
            "resolved": 0,
            "accuracy": None,
            "avg_score": None,
            "summary_path": str(path),
        })
        continue
    data = json.loads(path.read_text())
    episodes = int(data.get("episodes") or 0)
    resolved = int(data.get("resolved") or 0)
    accuracy = (resolved / episodes) if episodes else 0.0
    rows.append({
        "stage": label,
        "eval_experiment": exp,
        "status": "ok",
        "episodes": episodes,
        "resolved": resolved,
        "accuracy": round(accuracy, 6),
        "avg_score": data.get("avg_score"),
        "summary_path": str(path),
    })

payload = {
    "run_group": run_group,
    "benchmark": benchmark,
    "stages": rows,
}
summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

with summary_csv.open("w", newline="") as f:
    fieldnames = [
        "stage", "eval_experiment", "status", "episodes",
        "resolved", "accuracy", "avg_score", "summary_path",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print()
print(f"  Benchmark : {benchmark}")
print(f"  Run group : {run_group}")
print()
for row in rows:
    if row["status"] != "ok":
        print(f"  {row['stage']:<22} missing")
        continue
    print(
        f"  {row['stage']:<22} "
        f"accuracy={row['accuracy']:.3f} "
        f"resolved={row['resolved']}/{row['episodes']} "
        f"avg_score={row['avg_score']}"
    )
print()
print(f"  JSON: {summary_json}")
print(f"  CSV : {summary_csv}")
PY
}
