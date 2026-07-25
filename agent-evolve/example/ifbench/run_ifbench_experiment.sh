#!/usr/bin/env bash
# run_ifbench_experiment.sh — ONE-command IFBench experiment driver.
#
# Unifies the rebuttal IFBench experiments (E2 组件 leave-out / E3 seeds /
# E4 K-sensitivity) under a single command with the *paper protocol*:
#
#   for each (model × ablation × K × seed):
#     1) TRAIN with evolution        (snapshots saved every K episodes)
#     2) EVAL every snapshot on VAL   (carrying the same cognitive flags)
#     3) EVAL every snapshot on TEST  (carrying the same cognitive flags)
#     4) SELECT the val-best snapshot, REPORT its TEST score
#
# Combos run concurrently (bounded by MAX_JOBS); episodes within a combo run
# concurrently (bounded by PARALLEL / EVAL_PARALLEL). Each combo logs to its
# own file so the terminal stays readable. A final summary.csv aggregates
# val-selected test scores across all combos.
#
# Why a dedicated driver: the generic checkpoint-eval script does NOT pass
# --cognitive-mode/--enabled-organs, which would re-expose disabled organs at
# eval time and break leave-out ablations. This driver threads the cognitive
# flags identically through train AND eval.
#
# ─── Usage ────────────────────────────────────────────────────────────────
#   # E2 — component leave-out, 4 organs × 3 models:
#   ABLATIONS="no_sense no_world_model no_decide no_value" \
#   MODELS="deepseek/deepseek-v3.2 z-ai/glm-5.1 qwen/qwen3-30b-a3b-instruct-2507" \
#     bash example/ifbench/run_ifbench_experiment.sh
#
#   # E3 — statistical (3 seeds), full SWDV, 3 models:
#   ABLATIONS="full" SEEDS="1 2 3" \
#   MODELS="deepseek/deepseek-v3.2 z-ai/glm-5.1 qwen/qwen3-30b-a3b-instruct-2507" \
#     bash example/ifbench/run_ifbench_experiment.sh
#
#   # E4 — K-sensitivity, full SWDV, 3 models:
#   ABLATIONS="full" KS="10 20" \
#   MODELS="deepseek/deepseek-v3.2 z-ai/glm-5.1 qwen/qwen3-30b-a3b-instruct-2507" \
#     bash example/ifbench/run_ifbench_experiment.sh
#
#   # Dry run (print commands only), or quick smoke:
#   DRY_RUN=1 ABLATIONS="full" bash example/ifbench/run_ifbench_experiment.sh
#   EPISODES=5 ABLATIONS="full" bash example/ifbench/run_ifbench_experiment.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

# ─── Normalize proxy env vars (httpx requires an explicit scheme) ────────────
# e.g. all_proxy=socks://host:port breaks httpx ("Unknown scheme for proxy
# URL"); rewrite to socks5://, and bare host:port to http://host:port.
for _var in http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY; do
  _val="${!_var:-}"
  [[ -z "$_val" ]] && continue
  if [[ "$_val" == socks://* ]]; then
    export "$_var"="socks5://${_val#socks://}"
  elif [[ "$_val" != *://* ]] && [[ "$_val" =~ ^[^/[:space:]]+:[0-9]+$ ]]; then
    export "$_var"="http://${_val}"
  fi
done

# Per-model MODEL_ID must win over any MODEL_ID in .env. main.py defaults to
# load_dotenv(override=1); force override off so the value we export per combo
# is not clobbered.
export CELLULAR_DOTENV_OVERRIDE=0

# ─── Matrix ───────────────────────────────────────────────────────────────
MODELS="${MODELS:-deepseek/deepseek-v3.2 z-ai/glm-5.1 qwen/qwen3-30b-a3b-instruct-2507}"
ABLATIONS="${ABLATIONS:-full}"          # full | no_swdv | no_sense | no_world_model | no_decide | no_value
KS="${KS:-5}"                            # evolve-every values (K-sensitivity)
SEEDS="${SEEDS:-1}"                      # repeated-run ids (LLM-sampling variance)

# ─── Run params ─────────────────────────────────────────────────────────────
EPISODES="${EPISODES:-100}"
MAX_TURNS="${MAX_TURNS:-20}"
PARALLEL="${PARALLEL:-}"                 # train episode workers/cycle (default: =K)
EVAL_PARALLEL="${EVAL_PARALLEL:-20}"     # eval episode workers (MUST be >=2 so eval_summary.json is written)
VAL_EPISODES="${VAL_EPISODES:-}"         # cap #val tasks per checkpoint (default: full val set) — for smoke runs
TEST_EPISODES="${TEST_EPISODES:-}"       # cap #test tasks per checkpoint (default: full test set) — for smoke runs
TEST_FINAL="${TEST_FINAL:-1}"            # also test the FINAL checkpoint (for final-vs-val / R4); 0 = test val-best only
FORCE_RETRAIN="${FORCE_RETRAIN:-}"       # set to re-train even if snapshots already exist
MAX_JOBS="${MAX_JOBS:-3}"                # concurrent combos
DRY_RUN="${DRY_RUN:-}"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
GROUP="${GROUP:-ifbench_experiment_${RUN_STAMP}}"
GROUP_DIR="monitor/raw_logs/${GROUP}"
LOG_DIR="${LOG_DIR:-logs/${GROUP}}"
PARTS_DIR="${GROUP_DIR}/parts"
mkdir -p "$LOG_DIR" "$PARTS_DIR"

# ─── Isolation seed ─────────────────────────────────────────────────────────
# Each combo trains in its OWN copy of the skills tree. Without this, all
# combos mutate the shared repo skills/ dir and contaminate each other's
# learned library (and the evolution engine could even edit the fixed
# cognitive scaffold across runs). Capture a pristine seed ONCE here.
# NOTE: ensure `skills/` is git-clean before running (e.g. `git checkout -- skills`).
SEED_SKILLS="${GROUP_DIR}/_seed_skills"
if [[ -z "$DRY_RUN" && ! -d "$SEED_SKILLS" ]]; then
    cp -r skills "$SEED_SKILLS"
fi

if [[ "$EVAL_PARALLEL" -lt 2 ]]; then
    echo "ERROR: EVAL_PARALLEL must be >= 2 (parallel eval writes eval_summary.json used for selection)." >&2
    exit 1
fi

# ─── Dataset (offline) ───────────────────────────────────────────────────────
LOCAL_DATA_DIR="environment/tasks/ifbench/dataset"
VAL_FILE="${LOCAL_DATA_DIR}/ifbench_val.jsonl"
TEST_FILE="${LOCAL_DATA_DIR}/ifbench_test.jsonl"
TRAIN_FILE="${LOCAL_DATA_DIR}/ifbench_train.jsonl"
for f in "$TRAIN_FILE" "$VAL_FILE" "$TEST_FILE"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing $f — run: python environment/tasks/ifbench/scripts/prepare_ifbench_dataset.py" >&2
        exit 1
    fi
done
VAL_COUNT=$(wc -l < "$VAL_FILE" | tr -d ' ')
TEST_COUNT=$(wc -l < "$TEST_FILE" | tr -d ' ')
export IFBENCH_LOCAL_DATASET="${IFBENCH_LOCAL_DATASET:-${LOCAL_DATA_DIR}}"
export IFBENCH_OFFLINE="${IFBENCH_OFFLINE:-1}"
export LLM_PROVIDER="${LLM_PROVIDER:-openai}"

sanitize() { printf '%s' "$1" | tr '/:,.' '____'; }

# ablation → cognitive-mode + enabled-organs (empty mode = default full SWDV)
mode_for() {
    case "$1" in
        full) echo "" ;;
        no_swdv) echo "no_swdv" ;;
        no_sense|no_world_model|no_decide|no_value) echo "swdv_partial" ;;
        *) echo "ERR" ;;
    esac
}
organs_for() {
    case "$1" in
        no_sense) echo "world_model,decide,value" ;;
        no_world_model) echo "sense,decide,value" ;;
        no_decide) echo "sense,world_model,value" ;;
        no_value) echo "sense,world_model,decide" ;;
        *) echo "" ;;
    esac
}

throttle() {
    while [[ "$(jobs -pr | wc -l | tr -d ' ')" -ge "$MAX_JOBS" ]]; do sleep 2; done
}

run_combo() {
    local model="$1" ablation="$2" k="$3" seed="$4"
    local mode organs par exp mtag logf run_skills
    mode="$(mode_for "$ablation")"; organs="$(organs_for "$ablation")"
    if [[ "$mode" == "ERR" ]]; then echo "Bad ablation: $ablation" >&2; return 1; fi
    par="${PARALLEL:-$k}"
    mtag="$(sanitize "$model")"
    exp="${GROUP}__${ablation}__k${k}__seed${seed}__${mtag}"
    logf="${LOG_DIR}/${exp}.log"
    run_skills="${GROUP_DIR}/skills/${exp}"   # isolated per-combo working dir

    # cognitive flags shared by train + eval
    local -a cflags=()
    [[ -n "$mode" ]] && cflags+=(--cognitive-mode "$mode")
    [[ -n "$organs" ]] && cflags+=(--enabled-organs "$organs")

    if [[ -n "$DRY_RUN" ]]; then
        echo "[DRY] combo exp=$exp model=$model mode=${mode:-swdv(full)} organs=${organs:-<all>} K=$k par=$par"
        echo "[DRY]   skills-dir (isolated): $run_skills  (seeded from $SEED_SKILLS)"
        echo "[DRY]   train: python main.py --evolve --task ifbench:train --episodes $EPISODES --evolve-every $k --max-turns $MAX_TURNS --parallel-episodes $par --experiment $exp --skills-dir $run_skills ${cflags[*]}  (skipped if snapshots complete)"
        echo "[DRY]   eval : VAL on every checkpoint → select val-best → TEST val-best${TEST_FINAL:+ (+final)}; dirs nested under monitor/raw_logs/$exp/evals/"
        return 0
    fi

    throttle
    (
        local snap_root="monitor/raw_logs/${exp}/skill_files"

        # ── Resume-aware training: skip if this combo's snapshots are already
        # complete (e.g. re-running the same GROUP after a kill). Fresh combos
        # train in an isolated skills dir; completed ones jump straight to eval.
        local expected have
        expected=$(( EPISODES / k + 1 ))
        have=0
        [[ -d "$snap_root" ]] && have=$(find "$snap_root" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')
        if [[ -z "${FORCE_RETRAIN:-}" && "$have" -ge "$expected" ]]; then
            echo "===== RESUME ${exp}: ${have} snapshots present (>= ${expected}) — SKIP training ====="
        else
            rm -rf "$run_skills"; mkdir -p "$(dirname "$run_skills")"
            cp -r "$SEED_SKILLS" "$run_skills"
            echo "===== TRAIN ${exp} ====="
            MODEL_ID="$model" IFBENCH_SPLIT=train \
                python main.py --evolve --task "ifbench:train" \
                --episodes "$EPISODES" --evolve-every "$k" --max-turns "$MAX_TURNS" \
                --parallel-episodes "$par" --experiment "$exp" \
                --skills-dir "$run_skills" "${cflags[@]}"
        fi

        if [[ ! -d "$snap_root" ]]; then echo "ERROR: no snapshots under $snap_root"; exit 1; fi
        mapfile -t snaps < <(python3 - "$snap_root" <<'PY'
import sys; from pathlib import Path
root=Path(sys.argv[1])
for p in sorted(x for x in root.iterdir() if x.is_dir()):
    if any(p.rglob("SKILL.md")): print(p)
PY
)

        # ── VAL on EVERY checkpoint (nested under <exp>/evals/, resume-safe) ──
        local vep sname eval_exp
        vep="${VAL_EPISODES:-$VAL_COUNT}"
        for snap in "${snaps[@]}"; do
            sname="$(basename "$snap")"
            eval_exp="${exp}/evals/val__${sname}"
            if [[ -f "monitor/raw_logs/${eval_exp}/eval_summary.json" ]]; then
                echo "----- skip VAL ${sname} (already done) -----"; continue
            fi
            echo "===== EVAL val ${sname} ====="
            MODEL_ID="$model" IFBENCH_SPLIT=val \
                python main.py --eval --task "ifbench:val" \
                --episodes "$vep" --max-turns "$MAX_TURNS" \
                --parallel-episodes "$EVAL_PARALLEL" \
                --experiment "$eval_exp" --skills-dir "$snap" "${cflags[@]}"
        done

        # ── Select the val-best checkpoint (+ final), then TEST only those.
        # Paper protocol: report test of the val-selected checkpoint. We also
        # test the FINAL checkpoint (TEST_FINAL=1, default) for the final-vs-val
        # reliability analysis (3RcQ R4); set TEST_FINAL=0 to test best only. ──
        local best_snap final_snap
        read -r best_snap final_snap < <(python3 - "$exp" <<'PY'
import json, sys
from pathlib import Path
exp = sys.argv[1]
vd = Path("monitor/raw_logs") / exp / "evals"
val = {}
for d in vd.glob("val__*"):
    f = d / "eval_summary.json"
    if f.exists():
        val[d.name[len("val__"):]] = (json.loads(f.read_text()).get("avg_score") or -1.0)
if not val:
    print(""); sys.exit()
best = max(val, key=lambda s: val[s])
final = sorted(val)[-1]   # snapshot names are seq-prefixed → last = final
print(best, final)
PY
)
        local tep; tep="${TEST_EPISODES:-$TEST_COUNT}"
        local -a to_test=()
        [[ -n "$best_snap" ]] && to_test+=("$best_snap")
        if [[ "${TEST_FINAL:-1}" != "0" && -n "$final_snap" && "$final_snap" != "$best_snap" ]]; then
            to_test+=("$final_snap")
        fi
        for sname in "${to_test[@]}"; do
            eval_exp="${exp}/evals/test__${sname}"
            if [[ -f "monitor/raw_logs/${eval_exp}/eval_summary.json" ]]; then
                echo "----- skip TEST ${sname} (already done) -----"; continue
            fi
            echo "===== EVAL test ${sname} (val-selected) ====="
            MODEL_ID="$model" IFBENCH_SPLIT=test \
                python main.py --eval --task "ifbench:test" \
                --episodes "$tep" --max-turns "$MAX_TURNS" \
                --parallel-episodes "$EVAL_PARALLEL" \
                --experiment "$eval_exp" --skills-dir "$snap_root/$sname" "${cflags[@]}"
        done

        # ── Aggregate from nested <exp>/evals/ (val=all, test=selected) ──
        python3 - "$exp" "$model" "$ablation" "$k" "$seed" "$PARTS_DIR" <<'PY'
import json, sys
from pathlib import Path
exp, model, ablation, k, seed, parts_dir = sys.argv[1:7]
ev = Path("monitor/raw_logs") / exp / "evals"

def load(prefix):
    out = {}
    for d in ev.glob(f"{prefix}__*"):
        f = d / "eval_summary.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        out[d.name[len(prefix) + 2:]] = {"avg": data.get("avg_score"),
                                         "resolved": data.get("resolved"),
                                         "episodes": data.get("episodes")}
    return out

val, test = load("val"), load("test")
row = {"group_exp": exp, "model": model, "ablation": ablation, "K": int(k), "seed": int(seed)}
if val:
    best = max(val, key=lambda s: (val[s]["avg"] if val[s]["avg"] is not None else -1))
    row["val_best_snapshot"] = best
    row["val_avg"] = val[best]["avg"]
    row["test_avg_at_val_best"] = (test.get(best) or {}).get("avg")
    row["test_resolved_at_val_best"] = (test.get(best) or {}).get("resolved")
    row["test_episodes"] = (test.get(best) or {}).get("episodes")
    final = sorted(val)[-1]
    row["final_snapshot"] = final
    row["test_avg_at_final"] = (test.get(final) or {}).get("avg")
Path(parts_dir).mkdir(parents=True, exist_ok=True)
(Path(parts_dir) / f"{exp}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
print(f"  [agg] {exp}: val_best={row.get('val_best_snapshot')} "
      f"val={row.get('val_avg')} test@valbest={row.get('test_avg_at_val_best')} "
      f"test@final={row.get('test_avg_at_final')}")
PY
    ) >"$logf" 2>&1 &
    echo "launched ${exp}  (log: ${logf})"
}

echo "══════════════════════════════════════════════════════════"
echo "  IFBench unified experiment — VAL(all ckpts) → select → TEST(best${TEST_FINAL:++final})"
echo "  Group      : ${GROUP}"
echo "  Models     : ${MODELS}"
echo "  Ablations  : ${ABLATIONS}"
echo "  K values   : ${KS}     Seeds: ${SEEDS}"
echo "  Episodes   : ${EPISODES}   Max turns: ${MAX_TURNS}"
echo "  Eval sizes : val=${VAL_COUNT}  test=${TEST_COUNT}   Test final too: ${TEST_FINAL}"
echo "  MAX_JOBS   : ${MAX_JOBS}   EVAL_PARALLEL: ${EVAL_PARALLEL}"
echo "  Eval dirs  : nested under monitor/raw_logs/<combo>/evals/"
echo "  Logs       : ${LOG_DIR}"
echo "══════════════════════════════════════════════════════════"

PIDS=(); NAMES=()
for model in $MODELS; do
    [[ -z "$model" ]] && continue
    for ablation in $ABLATIONS; do
        for k in $KS; do
            for seed in $SEEDS; do
                run_combo "$model" "$ablation" "$k" "$seed"
                if [[ -z "$DRY_RUN" ]]; then
                    PIDS+=("$!"); NAMES+=("${ablation}/k${k}/seed${seed}/${model}")
                fi
            done
        done
    done
done

[[ -n "$DRY_RUN" ]] && { echo "DRY_RUN: nothing launched."; exit 0; }

status=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then echo "[OK]   ${NAMES[$i]}"; else echo "[FAIL] ${NAMES[$i]}"; status=1; fi
done

# Final summary CSV across all combos.
python3 - "$PARTS_DIR" "${GROUP_DIR}/summary.csv" <<'PY'
import csv, json, sys
from pathlib import Path
parts, out_csv = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(p.read_text()) for p in sorted(parts.glob("*.json"))]
cols = ["model","ablation","K","seed","val_best_snapshot","val_avg",
        "test_avg_at_val_best","test_resolved_at_val_best","test_episodes",
        "final_snapshot","test_avg_at_final","group_exp"]
with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({c: r.get(c) for c in cols})
print("\n════════ SUMMARY (val-selected → test) ════════")
for r in rows:
    print(f"  {r.get('model'):<38} {r.get('ablation'):<16} K={r.get('K')} seed={r.get('seed')}  "
          f"val={r.get('val_avg')}  test@valbest={r.get('test_avg_at_val_best')}  "
          f"test@final={r.get('test_avg_at_final')}")
print(f"  CSV: {out_csv}")
PY

exit "$status"
