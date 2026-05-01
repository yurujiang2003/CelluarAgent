#!/usr/bin/env bash
# run_terminal_bench_2_eval_checkpoints.sh — Evaluate every saved skill
# checkpoint on Terminal-Bench 2 (held-out test set).
#
# For a training run on Terminal-Bench (TB-1) with full skill-file snapshots
# under:
#   monitor/raw_logs/<TRAIN_EXPERIMENT>/skill_files/<seq>_<tag>/
# this script evaluates each checkpoint on TB-2's test set, then writes
# aggregate accuracy summaries (JSON + CSV).
#
# Train (TB-1) → Test (TB-2) is the cross-distribution OOD evaluation
# protocol used by this project; TB-2 is treated as the held-out test pool.
#
# Usage:
#   TRAIN_EXPERIMENT=<tb1_train_run> \
#     bash example/run_terminal_bench_2_eval_checkpoints.sh
#
#   CHECKPOINT_ROOT=monitor/raw_logs/<tb1_train_run>/skill_files \
#     bash example/run_terminal_bench_2_eval_checkpoints.sh
#
#   PARALLEL=8 MAX_TURNS=80 TRAIN_EXPERIMENT=<tb1_train_run> \
#     bash example/run_terminal_bench_2_eval_checkpoints.sh
#
#   RESUME=1 RUN_GROUP=<existing_run_group> TRAIN_EXPERIMENT=<tb1_train_run> \
#     bash example/run_terminal_bench_2_eval_checkpoints.sh
#
#   DRY_RUN=1 TRAIN_EXPERIMENT=<tb1_train_run> bash example/run_terminal_bench_2_eval_checkpoints.sh
#
# Prerequisites:
#   - Docker must be installed and running
#   - TB-2 dataset prepared:
#       python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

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

# ─── Dataset selection (TB-2 test pool, fixed) ────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/terminal_bench_2/data"
EVAL_FILE="${LOCAL_DATA_DIR}/test_instances.jsonl"

if [[ ! -f "$EVAL_FILE" ]]; then
  echo "ERROR: evaluation dataset not found: $EVAL_FILE"
  echo "Run: python environment/tasks/terminal_bench_2/scripts/prepare_tb2_dataset.py"
  exit 1
fi

EVAL_COUNT=$(wc -l < "$EVAL_FILE" | tr -d ' ')

# ─── Checkpoint selection ─────────────────────────────────────────────────────
TRAIN_EXPERIMENT="${TRAIN_EXPERIMENT:-}"
if [[ -n "${CHECKPOINT_ROOT:-}" ]]; then
  CHECKPOINT_ROOT="$CHECKPOINT_ROOT"
elif [[ -n "$TRAIN_EXPERIMENT" ]]; then
  CHECKPOINT_ROOT="monitor/raw_logs/${TRAIN_EXPERIMENT}/skill_files"
else
  echo "ERROR: set TRAIN_EXPERIMENT=<training run name> or CHECKPOINT_ROOT=<skill_files dir>."
  exit 1
fi

if [[ ! -d "$CHECKPOINT_ROOT" ]]; then
  echo "ERROR: checkpoint root not found: $CHECKPOINT_ROOT"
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
  echo "ERROR: no checkpoint directories containing SKILL.md found under $CHECKPOINT_ROOT"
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
RUN_GROUP="${RUN_GROUP:-tb2_checkpoint_eval_${_MODEL_SLUG}_${TRAIN_LABEL}_$(date +%Y%m%d_%H%M%S)}"
PARALLEL="${PARALLEL:-4}"
MAX_TURNS="${MAX_TURNS:-50}"
RESUME="${RESUME:-}"
DRY_RUN="${DRY_RUN:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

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

OUTPUT_ROOT="monitor/raw_logs/${RUN_GROUP}"
SUMMARY_JSON="${OUTPUT_ROOT}/checkpoint_eval_summary.json"
SUMMARY_CSV="${OUTPUT_ROOT}/checkpoint_eval_summary.csv"
mkdir -p "$OUTPUT_ROOT"

# Extract task_id list from eval JSONL (deterministic order from prepare script)
TASK_IDS_FILE="${OUTPUT_ROOT}/tb2_test_ids.txt"
python3 -c "
import json, sys
with open('$EVAL_FILE') as f:
    for line in f:
        line = line.strip()
        if line:
            print(json.loads(line)['task_id'])
" > "$TASK_IDS_FILE"
TASK_COUNT=$(wc -l < "$TASK_IDS_FILE" | tr -d ' ')

echo "══════════════════════════════════════════════════════════"
echo "  TB-2 CHECKPOINT EVALUATION (frozen skills per checkpoint)"
echo "  Training run       : ${TRAIN_LABEL}"
echo "  Checkpoint root    : ${CHECKPOINT_ROOT}"
echo "  Checkpoints        : ${#CHECKPOINT_DIRS[@]}"
echo "  Run group          : ${RUN_GROUP}"
echo "  Eval dataset       : ${EVAL_FILE}"
echo "  Eval task count    : ${TASK_COUNT} / ${EVAL_COUNT}"
echo "  Parallel workers   : ${PARALLEL} (per checkpoint, xargs over task_ids)"
echo "  Max turns          : ${MAX_TURNS}"
echo "  Skip existing      : ${SKIP_EXISTING} (resumable via RUN_GROUP=...)"
echo "  LLM                : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
echo "══════════════════════════════════════════════════════════"
echo ""

# ─── Per-(checkpoint, task) eval ──────────────────────────────────────────────
# Args: $1 = checkpoint_dir, $2 = checkpoint_name, $3 = task_id
run_one_task() {
  local ckpt_dir=$1 ckpt_name=$2 tid=$3
  local out_dir="${OUTPUT_ROOT}/${ckpt_name}/${tid}"
  local log_file="${out_dir}/eval.log"
  local marker="${out_dir}/.done"

  if [[ "$SKIP_EXISTING" == "1" && -f "$marker" ]]; then
    return 0
  fi

  mkdir -p "$out_dir"
  rm -f "$log_file"

  local started=$(date +%s)
  (
    export EXPERIMENT="${RUN_GROUP}__${ckpt_name}__${tid}"
    export EPISODES=1
    export MAX_TURNS="$MAX_TURNS"
    export EVAL=1
    export SKILLS_DIR="$ckpt_dir"
    export TB2_TASK_ID="$tid"
    export TB2_SPLIT=test
    bash example/run_terminal_bench_2.sh
  ) > "$log_file" 2>&1
  local rc=$?
  local ended=$(date +%s)
  local dur=$((ended - started))

  local score
  score=$(grep -oE "Score: [0-9.]+" "$log_file" | tail -1 | awk '{print $2}')
  [[ -z "$score" ]] && score="missing"

  cat > "${out_dir}/summary.json" <<EOF
{
  "checkpoint": "${ckpt_name}",
  "task_id": "${tid}",
  "model_id": "${MODEL_ID:-default}",
  "rc": ${rc},
  "duration_sec": ${dur},
  "score": "${score}",
  "max_turns": ${MAX_TURNS}
}
EOF

  if [[ $rc -eq 0 ]]; then
    touch "$marker"
  fi
  return $rc
}
export -f run_one_task
export OUTPUT_ROOT MAX_TURNS RUN_GROUP MODEL_ID SKIP_EXISTING

# ─── Loop checkpoints ─────────────────────────────────────────────────────────
fail=0
for ckpt_dir in "${CHECKPOINT_DIRS[@]}"; do
  ckpt_name="$(basename "$ckpt_dir")"
  ckpt_summary="${OUTPUT_ROOT}/${ckpt_name}"

  if [[ -n "$RESUME" ]]; then
    done_count=$(find "$ckpt_summary" -name .done 2>/dev/null | wc -l)
    if [[ "$done_count" -ge "$TASK_COUNT" ]]; then
      echo "Skipping ${ckpt_name}: ${done_count}/${TASK_COUNT} already done."
      continue
    fi
  fi

  echo "──────────────────────────────────────────────────────────"
  echo "Evaluating checkpoint: ${ckpt_name}"
  echo "  Skills dir : ${ckpt_dir}"
  echo "  Output dir : ${ckpt_summary}"

  if [[ -n "$DRY_RUN" ]]; then
    echo "  DRY_RUN=1 — would launch ${TASK_COUNT} tasks, ${PARALLEL}-way parallel"
    continue
  fi

  # xargs -P over task_ids; pass ckpt_dir + ckpt_name as fixed args.
  # xargs returns 123 if any child returned 1-125; track it as a fail signal.
  xargs -P "$PARALLEL" -I {} \
    bash -c 'run_one_task "$1" "$2" "$3"' _ "$ckpt_dir" "$ckpt_name" {} \
    < "$TASK_IDS_FILE"
  xargs_rc=$?
  if [[ $xargs_rc -ne 0 ]]; then
    echo "WARN: ${ckpt_name}: xargs exited with rc=${xargs_rc} (some tasks failed)"
    fail=1
  fi

  done_count=$(find "${ckpt_summary}" -name .done 2>/dev/null | wc -l)
  if [[ "$done_count" -lt "$TASK_COUNT" ]]; then
    echo "WARN: ${ckpt_name}: ${done_count}/${TASK_COUNT} tasks completed (expected ${TASK_COUNT})"
    fail=1
  fi
done

if [[ -n "$DRY_RUN" ]]; then
  echo ""
  echo "DRY_RUN=1 set; no evaluations were launched."
  exit 0
fi

# ─── Per-checkpoint pass-count aggregation ────────────────────────────────────
python3 - "$RUN_GROUP" "$OUTPUT_ROOT" "$SUMMARY_JSON" "$SUMMARY_CSV" "${CHECKPOINT_DIRS[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

run_group = sys.argv[1]
output_root = Path(sys.argv[2])
summary_json = Path(sys.argv[3])
summary_csv = Path(sys.argv[4])
checkpoint_dirs = [Path(p) for p in sys.argv[5:]]

rows = []
for ckpt_dir in checkpoint_dirs:
    ckpt = ckpt_dir.name
    ckpt_root = output_root / ckpt
    if not ckpt_root.exists():
        rows.append({
            "checkpoint": ckpt,
            "status": "missing",
            "tasks_attempted": 0,
            "tasks_done": 0,
            "passed": 0,
            "pass_rate": None,
        })
        continue

    attempted = passed = done = 0
    for task_dir in ckpt_root.iterdir():
        if not task_dir.is_dir():
            continue
        sj = task_dir / "summary.json"
        if not sj.exists():
            continue
        attempted += 1
        if (task_dir / ".done").exists():
            done += 1
        try:
            d = json.loads(sj.read_text())
            score = str(d.get("score", ""))
            if score.startswith("1.") or score == "1":
                passed += 1
        except Exception:
            pass

    pass_rate = (passed / attempted) if attempted else 0.0
    rows.append({
        "checkpoint": ckpt,
        "status": "ok" if attempted else "empty",
        "tasks_attempted": attempted,
        "tasks_done": done,
        "passed": passed,
        "pass_rate": round(pass_rate, 6),
    })

payload = {"run_group": run_group, "checkpoints": rows}
summary_json.parent.mkdir(parents=True, exist_ok=True)
summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

with summary_csv.open("w", newline="") as f:
    fieldnames = ["checkpoint", "status", "tasks_attempted", "tasks_done", "passed", "pass_rate"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\n══════════════════════════════════════════════════════════")
print("  CHECKPOINT EVALUATION SUMMARY")
print("══════════════════════════════════════════════════════════")
for row in rows:
    if row["status"] != "ok":
        print(f"  {row['checkpoint']:<28} {row['status']}")
        continue
    print(
        f"  {row['checkpoint']:<28} "
        f"pass_rate={row['pass_rate']:.3f} "
        f"passed={row['passed']}/{row['tasks_attempted']} "
        f"done_marker={row['tasks_done']}"
    )
print(f"  JSON: {summary_json}")
print(f"  CSV : {summary_csv}")
print("══════════════════════════════════════════════════════════")
PY
agg_rc=$?
if [[ $agg_rc -ne 0 ]]; then
  echo "ERROR: per-checkpoint aggregation failed (rc=${agg_rc})"
  fail=1
fi

echo ""
echo "Next step: post-hoc val/test split + report"
echo "  python environment/tasks/terminal_bench_2/scripts/aggregate_eval_results.py \\"
echo "    --run-group ${RUN_GROUP}"

if [[ $fail -ne 0 ]]; then
  echo ""
  echo "FAIL: one or more checkpoints had incomplete tasks or aggregation issues."
  exit 1
fi
exit 0
