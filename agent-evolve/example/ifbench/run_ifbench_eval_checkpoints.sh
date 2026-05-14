#!/usr/bin/env bash
# run_ifbench_eval_checkpoints.sh — Evaluate every saved skill checkpoint
# from an IFBench training run on a held-out IFBench split.
#
# For a training run with full skill-file snapshots under:
#   monitor/raw_logs/<TRAIN_EXPERIMENT>/skill_files/<seq>_<tag>/
# this script evaluates each checkpoint on the same frozen evaluation
# set, then writes aggregate accuracy summaries.
#
# Auto-resume: per-checkpoint summaries that already exist are skipped
# automatically (the main.py runner also picks up its own intermediate
# state when --resume is set). Set ``RESUME=0`` to force a re-run.
#
# Default eval pool: ``ifbench_val.jsonl`` (50 prompts). This mirrors
# the SWE-Bench checkpoint-eval convention — the val pool drives
# checkpoint selection during / after training, and the BEST
# checkpoint is then re-run on ``ifbench_test.jsonl`` (100 prompts) to
# get the final reported number. To do that final run, just rerun
# this script with EVAL_DATASET_FILE=ifbench_test.jsonl pointed at the
# best checkpoint (or simply leave it pointing at the whole skill_files
# directory and let the script evaluate every checkpoint on test too).
#
# Usage:
#   # Default: evaluate every checkpoint on val (selection pool).
#   TRAIN_EXPERIMENT=ifbench_train_parallel_<…> \
#     bash example/ifbench/run_ifbench_eval_checkpoints.sh
#
#   # Final-score run on test pool for the best checkpoint.
#   EVAL_DATASET_FILE=ifbench_test.jsonl TRAIN_EXPERIMENT=… \
#     bash example/ifbench/run_ifbench_eval_checkpoints.sh
#
#   # Run on the full upstream pool (300 prompts) for cross-checking
#   # against the IFBench paper.
#   EVAL_DATASET_FILE=ifbench_full.jsonl TRAIN_EXPERIMENT=… \
#     bash example/ifbench/run_ifbench_eval_checkpoints.sh
#
#   CHECKPOINT_ROOT=monitor/raw_logs/<train_exp>/skill_files \
#     bash example/ifbench/run_ifbench_eval_checkpoints.sh
#
#   DRY_RUN=1 TRAIN_EXPERIMENT=… \
#     bash example/ifbench/run_ifbench_eval_checkpoints.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# ─── Normalize proxy env vars ─────────────────────────────────────────────────
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# ─── Dataset selection ────────────────────────────────────────────────────────
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-environment/tasks/ifbench/dataset}"
# Default = val (50 prompts), the selection pool. Override to
# ifbench_test.jsonl (100 prompts) for the final-score run, matching
# the SWE-Bench baseline contract.
EVAL_DATASET_FILE="${EVAL_DATASET_FILE:-ifbench_val.jsonl}"
EVAL_FILE="${LOCAL_DATA_DIR}/${EVAL_DATASET_FILE}"

if [[ ! -f "$EVAL_FILE" ]]; then
  echo "ERROR: evaluation dataset not found: $EVAL_FILE" >&2
  echo "Set EVAL_DATASET_FILE to an existing JSONL file under ${LOCAL_DATA_DIR}/." >&2
  echo "Available files:" >&2
  ls -1 "${LOCAL_DATA_DIR}"/*.jsonl 2>/dev/null | sed 's,^,  ,' >&2 || true
  exit 1
fi

export IFBENCH_LOCAL_DATASET="${IFBENCH_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"
# Derive the ``split`` name from the filename: ifbench_test.jsonl → test.
# Same convention as omni_math / swebench so EVAL_DATASET_FILE alone
# fully pins the eval pool. Fall back to ``test`` if the filename
# doesn't follow the convention.
_BASENAME="$(basename "$EVAL_DATASET_FILE")"
case "$_BASENAME" in
  ifbench_*.jsonl)
    _STEM="${_BASENAME#ifbench_}"
    IFBENCH_EVAL_SPLIT="${_STEM%.jsonl}"
    ;;
  *.jsonl)
    IFBENCH_EVAL_SPLIT="${_BASENAME%.jsonl}"
    ;;
  *)
    IFBENCH_EVAL_SPLIT="test"
    ;;
esac
export IFBENCH_SPLIT="${IFBENCH_SPLIT:-${IFBENCH_EVAL_SPLIT}}"
export IFBENCH_OFFLINE="${IFBENCH_OFFLINE:-1}"

EVAL_COUNT=$(wc -l < "$EVAL_FILE" | tr -d ' ')

# ─── Checkpoint selection ─────────────────────────────────────────────────────
TRAIN_EXPERIMENT="${TRAIN_EXPERIMENT:-}"
if [[ -n "${CHECKPOINT_ROOT:-}" ]]; then
  CHECKPOINT_ROOT="$CHECKPOINT_ROOT"
elif [[ -n "$TRAIN_EXPERIMENT" ]]; then
  CHECKPOINT_ROOT="monitor/raw_logs/${TRAIN_EXPERIMENT}/skill_files"
else
  echo "ERROR: set TRAIN_EXPERIMENT=<training run name> or CHECKPOINT_ROOT=<skill_files dir>." >&2
  exit 1
fi

if [[ ! -d "$CHECKPOINT_ROOT" ]]; then
  echo "ERROR: checkpoint root not found: $CHECKPOINT_ROOT" >&2
  echo "Expected full skill-file snapshots, e.g. monitor/raw_logs/<train_exp>/skill_files/0000_initial/" >&2
  exit 1
fi

mapfile -t CHECKPOINT_DIRS < <(python3 - "$CHECKPOINT_ROOT" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for path in sorted(p for p in root.iterdir() if p.is_dir()):
    if any(path.rglob("SKILL.md")):
        print(path)
PY
)

if [[ "${#CHECKPOINT_DIRS[@]}" -eq 0 ]]; then
  echo "ERROR: no checkpoint directories containing SKILL.md found under $CHECKPOINT_ROOT" >&2
  exit 1
fi

# ─── Run parameters ───────────────────────────────────────────────────────────
TRAIN_LABEL="${TRAIN_EXPERIMENT:-$(basename "$(dirname "$CHECKPOINT_ROOT")")}"
if [[ -z "${MODEL_ID:-}" && -f ".env" ]]; then
  _env_model_id=$(python3 -c 'from pathlib import Path
for line in Path(".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("MODEL_ID="):
        print(line.split("=", 1)[1].strip().strip("\"").strip("'"'"'"))
        break
' 2>/dev/null || true)
  [[ -n "$_env_model_id" ]] && MODEL_ID="$_env_model_id"
fi
export MODEL_ID="${MODEL_ID:-}"
_MODEL_SLUG=$(python3 -c 'import re,sys; print(re.sub(r"[^A-Za-z0-9._-]+", "_", sys.argv[1] or "default").strip("_") or "default")' "${MODEL_ID:-default}")
RUN_GROUP="${RUN_GROUP:-ifbench_checkpoint_eval_${_MODEL_SLUG}_${TRAIN_LABEL}_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-$EVAL_COUNT}"
PARALLEL="${PARALLEL:-50}"
MAX_TURNS="${MAX_TURNS:-20}"
# RESUME=1 (default): per-checkpoint skip when eval_summary.json exists,
# and pass --resume to main.py so per-episode caches are reused.
# RESUME=0: re-run every checkpoint.
RESUME="${RESUME:-1}"
DRY_RUN="${DRY_RUN:-}"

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

SUMMARY_DIR="monitor/raw_logs/${RUN_GROUP}"
SUMMARY_JSON="${SUMMARY_DIR}/checkpoint_eval_summary.json"
SUMMARY_CSV="${SUMMARY_DIR}/checkpoint_eval_summary.csv"
mkdir -p "$SUMMARY_DIR"

echo "══════════════════════════════════════════════════════════"
echo "  IFBench CHECKPOINT EVALUATION"
echo "  Training run       : ${TRAIN_LABEL}"
echo "  Checkpoint root    : ${CHECKPOINT_ROOT}"
echo "  Checkpoints        : ${#CHECKPOINT_DIRS[@]}"
echo "  Run group          : ${RUN_GROUP}"
echo "  Eval dataset       : ${EVAL_FILE} (split key: ${IFBENCH_SPLIT})"
echo "  Eval episodes      : ${EPISODES} / ${EVAL_COUNT}"
echo "  Parallel workers   : ${PARALLEL}"
echo "  Max turns          : ${MAX_TURNS}"
echo "  Auto-resume        : ${RESUME}"
echo "  LLM                : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
echo "══════════════════════════════════════════════════════════"
echo ""

RESUME_FLAG=()
if [[ "$RESUME" != "0" ]]; then
  RESUME_FLAG=(--resume)
fi

for checkpoint_dir in "${CHECKPOINT_DIRS[@]}"; do
  checkpoint_name="$(basename "$checkpoint_dir")"
  eval_experiment="${RUN_GROUP}__${checkpoint_name}"
  eval_summary="monitor/raw_logs/${eval_experiment}/eval_summary.json"

  if [[ "$RESUME" != "0" && -f "$eval_summary" ]]; then
    echo "Skipping ${checkpoint_name}: summary already exists (${eval_summary})"
    continue
  fi

  echo "──────────────────────────────────────────────────────────"
  echo "Evaluating checkpoint: ${checkpoint_name}"
  echo "  Skills dir : ${checkpoint_dir}"
  echo "  Experiment : ${eval_experiment}"

  CMD=(
    python main.py
    --eval
    --experiment "$eval_experiment"
    --task "ifbench:${IFBENCH_SPLIT}"
    --episodes "$EPISODES"
    --max-turns "$MAX_TURNS"
    --parallel-episodes "$PARALLEL"
    --skills-dir "$checkpoint_dir"
  )
  if [[ "${#RESUME_FLAG[@]}" -gt 0 ]]; then
    CMD+=("${RESUME_FLAG[@]}")
  fi

  if [[ -n "$DRY_RUN" ]]; then
    printf '  DRY_RUN command:'
    printf ' %q' "${CMD[@]}"
    printf '\n'
  else
    "${CMD[@]}"
  fi
done

if [[ -n "$DRY_RUN" ]]; then
  echo ""
  echo "DRY_RUN=1 set; no evaluations were launched."
  exit 0
fi

python3 - "$RUN_GROUP" "$SUMMARY_JSON" "$SUMMARY_CSV" "${CHECKPOINT_DIRS[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

run_group = sys.argv[1]
summary_json = Path(sys.argv[2])
summary_csv = Path(sys.argv[3])
checkpoint_dirs = [Path(p) for p in sys.argv[4:]]

rows = []
for checkpoint_dir in checkpoint_dirs:
    checkpoint = checkpoint_dir.name
    eval_exp = f"{run_group}__{checkpoint}"
    path = Path("monitor/raw_logs") / eval_exp / "eval_summary.json"
    if not path.exists():
        rows.append({
            "checkpoint": checkpoint,
            "eval_experiment": eval_exp,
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
        "checkpoint": checkpoint,
        "eval_experiment": eval_exp,
        "status": "ok",
        "episodes": episodes,
        "resolved": resolved,
        "accuracy": round(accuracy, 6),
        "avg_score": data.get("avg_score"),
        "summary_path": str(path),
    })

payload = {
    "run_group": run_group,
    "checkpoints": rows,
}
summary_json.parent.mkdir(parents=True, exist_ok=True)
summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

with summary_csv.open("w", newline="") as f:
    fieldnames = [
        "checkpoint", "eval_experiment", "status", "episodes",
        "resolved", "accuracy", "avg_score", "summary_path",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\n══════════════════════════════════════════════════════════")
print("  IFBench CHECKPOINT EVALUATION SUMMARY")
print("══════════════════════════════════════════════════════════")
for row in rows:
    if row["status"] != "ok":
        print(f"  {row['checkpoint']:<24} missing")
        continue
    print(
        f"  {row['checkpoint']:<24} "
        f"accuracy={row['accuracy']:.3f} "
        f"resolved={row['resolved']}/{row['episodes']} "
        f"avg_score={row['avg_score']}"
    )
print(f"  JSON: {summary_json}")
print(f"  CSV : {summary_csv}")
print("══════════════════════════════════════════════════════════")
PY
