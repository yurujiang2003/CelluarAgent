#!/usr/bin/env bash
# run_swebench_eval_checkpoints.sh — Evaluate every saved skill checkpoint.
#
# For a training run with full skill-file snapshots under:
#   monitor/raw_logs/<TRAIN_EXPERIMENT>/skill_files/<seq>_<tag>/
# this script evaluates each checkpoint on the same frozen evaluation set,
# then writes aggregate accuracy summaries.
#
# Usage:
#   TRAIN_EXPERIMENT=swebench_par_20260427_120000 \
#     bash example/swebench/run_swebench_eval_checkpoints.sh
#
#   EVAL_DATASET_FILE=ood_val_instances.jsonl TRAIN_EXPERIMENT=... \
#     bash example/swebench/run_swebench_eval_checkpoints.sh
#
#   CHECKPOINT_ROOT=monitor/raw_logs/<train_exp>/skill_files \
#     bash example/swebench/run_swebench_eval_checkpoints.sh
#
#   DRY_RUN=1 TRAIN_EXPERIMENT=... bash example/swebench/run_swebench_eval_checkpoints.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# Harness reads HF cache for dataset metadata during eval — stay fully offline.
# export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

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
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-environment/tasks/swebench/data}"
EVAL_DATASET_FILE="${EVAL_DATASET_FILE:-test_instances.jsonl}"
EVAL_FILE="${LOCAL_DATA_DIR}/${EVAL_DATASET_FILE}"

if [[ ! -f "$EVAL_FILE" ]]; then
  echo "ERROR: evaluation dataset not found: $EVAL_FILE"
  echo "Set EVAL_DATASET_FILE to an existing JSONL file under ${LOCAL_DATA_DIR}/."
  exit 1
fi

export SWEBENCH_LOCAL_DATASET="${SWEBENCH_LOCAL_DATASET:-$LOCAL_DATA_DIR}"
export SWEBENCH_DATASET_FILE="$EVAL_DATASET_FILE"
export SWEBENCH_OFFLINE="${SWEBENCH_OFFLINE:-1}"

EVAL_COUNT=$(wc -l < "$EVAL_FILE" | tr -d ' ')

# ─── Auto-detect subset/split from manifest when possible ─────────────────────
# Derive the manifest key from the filename: ``<key>_instances.jsonl`` → <key>.
# Recognises every section produced by prepare_swebench_dataset.py
# (train, test, val, ood_test, ood_val, ...) so OOD/val files load the
# right subset/split instead of silently falling back to ``test``.
_MANIFEST="${LOCAL_DATA_DIR}/manifest.json"
_MANIFEST_KEY="${EVAL_DATASET_FILE%_instances.jsonl}"
if [[ "$_MANIFEST_KEY" == "$EVAL_DATASET_FILE" ]]; then
  _MANIFEST_KEY="test"  # filename did not match the convention; fall back
fi
if [[ -f "$_MANIFEST" ]]; then
  _MANIFEST_KEY=$(python3 -c "
import json, sys
m = json.load(open(sys.argv[1]))
key, fallback = sys.argv[2], 'test'
if isinstance(m.get(key), dict):
    print(key)
elif isinstance(m.get(fallback), dict):
    print(fallback)
else:
    print('')
" "$_MANIFEST" "$_MANIFEST_KEY" 2>/dev/null || echo "$_MANIFEST_KEY")
fi
if [[ -z "${SWEBENCH_SUBSET:-}" ]] && [[ -f "$_MANIFEST" ]] && [[ -n "$_MANIFEST_KEY" ]]; then
  _auto_subset=$(python3 -c "import json; m=json.load(open('$_MANIFEST')); print(m.get('$_MANIFEST_KEY',{}).get('subset',''))" 2>/dev/null || true)
  [[ -n "$_auto_subset" ]] && SWEBENCH_SUBSET="$_auto_subset"
fi
if [[ -z "${SWEBENCH_SPLIT:-}" ]] && [[ -f "$_MANIFEST" ]] && [[ -n "$_MANIFEST_KEY" ]]; then
  _auto_split=$(python3 -c "import json; m=json.load(open('$_MANIFEST')); print(m.get('$_MANIFEST_KEY',{}).get('split',''))" 2>/dev/null || true)
  [[ -n "$_auto_split" ]] && SWEBENCH_SPLIT="$_auto_split"
fi

export SWEBENCH_SUBSET="${SWEBENCH_SUBSET:-lite}"
export SWEBENCH_SPLIT="${SWEBENCH_SPLIT:-test}"
export SWEBENCH_TIMEOUT="${SWEBENCH_TIMEOUT:-60}"
export SWEBENCH_CONTAINER_TIMEOUT="${SWEBENCH_CONTAINER_TIMEOUT:-2h}"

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
  echo "Expected full skill-file snapshots, e.g. monitor/raw_logs/<train_exp>/skill_files/0000_initial/"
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
RUN_GROUP="${RUN_GROUP:-swebench_checkpoint_eval_${_MODEL_SLUG}_${TRAIN_LABEL}_$(date +%Y%m%d_%H%M%S)}"
EPISODES="${EPISODES:-$EVAL_COUNT}"
PARALLEL="${PARALLEL:-5}"
MAX_TURNS="${MAX_TURNS:-100}"
RESUME="${RESUME:-}"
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
echo "  CHECKPOINT EVALUATION (frozen skills per checkpoint)"
echo "  Training run       : ${TRAIN_LABEL}"
echo "  Checkpoint root    : ${CHECKPOINT_ROOT}"
echo "  Checkpoints        : ${#CHECKPOINT_DIRS[@]}"
echo "  Run group          : ${RUN_GROUP}"
echo "  Eval dataset       : ${EVAL_FILE} (manifest key: ${_MANIFEST_KEY:-<none>})"
echo "  Eval episodes      : ${EPISODES} / ${EVAL_COUNT}"
echo "  Parallel workers   : ${PARALLEL}"
echo "  Max turns          : ${MAX_TURNS}"
echo "  Subset/Split       : ${SWEBENCH_SUBSET}/${SWEBENCH_SPLIT}"
echo "  Offline            : ${SWEBENCH_OFFLINE}"
echo "  LLM                : ${LLM_PROVIDER} / ${MODEL_ID:-default}"
echo "══════════════════════════════════════════════════════════"
echo ""

# ─── Pre-flight: verify Docker images exist once for the evaluation set ───────
if [[ -n "$DRY_RUN" ]]; then
  echo "DRY_RUN=1: skipping Docker image pre-flight."
  echo ""
else
  echo "Checking Docker images for evaluation instances..."
  MISSING=$(python3 -c "
import json, subprocess, sys
with open('${EVAL_FILE}') as f:
    instances = [json.loads(l) for l in f if l.strip()]
missing = 0
for inst in instances[:int('${EPISODES}')]:
    iid = inst['instance_id']
    img = inst.get('image_name') or inst.get('docker_image')
    if img is None:
        img = f'docker.io/swebench/sweb.eval.x86_64.{iid.replace(\"__\", \"_1776_\")}:latest'.lower()
    r = subprocess.run(['docker', 'image', 'inspect', img], capture_output=True, timeout=10, check=False)
    if r.returncode != 0:
        missing += 1
        if missing <= 3:
            print(f'  MISSING: {img}', file=sys.stderr)
print(missing)
" 2>&1)
  MISS_COUNT=$(echo "$MISSING" | tail -1)
  if [[ "$MISS_COUNT" =~ ^[0-9]+$ ]] && [[ "$MISS_COUNT" -gt 0 ]]; then
    echo "$MISSING" | head -n -1
    echo ""
    echo "WARNING: $MISS_COUNT Docker image(s) missing locally."
    echo "Run: python environment/tasks/swebench/scripts/pull_swebench_images.py --dataset-path ${LOCAL_DATA_DIR}/"
    echo ""
    read -r -p "Continue anyway? [y/N] " ans
    if [[ "${ans,,}" != "y" ]]; then
      echo "Aborted."
      exit 1
    fi
  else
    echo "  All $EPISODES images present."
  fi
  echo ""
fi

RESUME_FLAG=()
if [[ -n "$RESUME" ]]; then
  RESUME_FLAG=(--resume)
fi

for checkpoint_dir in "${CHECKPOINT_DIRS[@]}"; do
  checkpoint_name="$(basename "$checkpoint_dir")"
  eval_experiment="${RUN_GROUP}__${checkpoint_name}"
  eval_summary="monitor/raw_logs/${eval_experiment}/eval_summary.json"

  if [[ -n "$RESUME" && -f "$eval_summary" ]]; then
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
    --task "swebench"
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
print("  CHECKPOINT EVALUATION SUMMARY")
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
