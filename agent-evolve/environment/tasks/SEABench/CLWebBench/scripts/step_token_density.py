"""Step count, prompt-token length, and information-density analyses.

Tests three hypotheses about why ICCL helps hard tasks but hurts easy ones:

  H_step (compromise behavior): adding history makes the agent's behavior
    converge toward "median" — hard tasks get FEWER steps (decisive guidance
    from precedent), easy tasks get MORE steps (over-elaboration based on
    elaborate precedents). We test this with within-task Δsteps.

  H_token (context-length cost): longer prompts cost attention regardless
    of content. Easy tasks have nothing to gain from extra context but pay
    the length cost. Tests Δreward ~ Δprompt_tokens within task.

  H_density (information density): the useful-content-per-token ratio of
    the prompt drives the effect. Hard tasks with high-coverage history
    have high info density; easy tasks with high-coverage history have
    LOW info density (most of it is redundant given the simple task).
    We define density = coverage / log(prompt_tokens + 1) as a simple proxy.

For each (task, k) observation we collect: reward, coverage, n_steps,
max_prompt_input_tokens_seen. Then per (cell, difficulty) we run within-task
analyses (mixed-effects + Spearman with task-clustered bootstrap).

Outputs:
    analysis/step_token_density.csv       (per cell × difficulty × IV × method)
    analysis/step_token_density.png       (4-panel: Δsteps, Δtokens, density, summary)
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, ttest_1samp
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_ROOT = ROOT.parent / ".agentlab_results"
DEFAULT_ATOMS = ROOT / "analysis" / "task_atoms.json"

DEFAULT_RUN_DIRS = [
    "2026-04-19_00-32-02_corpdesk-iccl-sweep",
    "2026-04-21_22-14-27_corpdesk-iccl-sweep",
    "2026-04-23_22-38-11_shop-iccl-sweep-1-47",
    "2026-04-25_20-17-24_shop-iccl-sweep-1-137",
]
CELL_LABELS = {
    ("google/gemini-3-flash-preview", "corpdesk"): "C_GC",
    ("qwen/qwen3.5-35b-a3b",          "corpdesk"): "C_QC",
    ("google/gemini-3-flash-preview", "shopping"): "S_GS",
    ("qwen/qwen3.5-35b-a3b",          "shopping"): "S_QS",
}
CELL_ORDER = ["C_GC", "C_QC", "S_GS", "S_QS"]
DIFF_ORDER = ["hard", "mid", "easy"]
DIFF_COLOR = {"hard": "tab:blue", "mid": "tab:gray", "easy": "tab:red"}


def _atoms_exact(atoms: list) -> set[tuple[str, str]]:
    return {
        (a[0], a[1])
        for a in atoms
        if isinstance(a, list) and len(a) >= 2 and (len(a) < 3 or a[2] == "semantic")
    }


def collect(search_root: Path, atoms_map: dict, run_dirs: list[str]) -> pd.DataFrame:
    rows = []
    for parent_name in run_dirs:
        parent = search_root / parent_name
        if not parent.is_dir():
            continue
        for cond in sorted(parent.iterdir()):
            sf = cond / "summary.json"
            if not sf.exists():
                continue
            try:
                summary = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            order = summary.get("task_order") or []
            if not order:
                continue
            env = summary.get("env") or ""
            model = summary.get("model_key") or ""
            policy = summary.get("history_policy") or ""
            k = int(summary.get("history_k") or 0)
            pos = {tid: i + 1 for i, tid in enumerate(order)}
            for sub in sorted(cond.iterdir()):
                trf = sub / "task_result.json"
                if not trf.exists():
                    continue
                try:
                    result = json.loads(trf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                tid = result.get("task_id") or sub.name.split("_", 1)[-1]
                if tid not in atoms_map:
                    continue
                position = pos.get(tid)
                if position is None:
                    continue
                cur = _atoms_exact(atoms_map[tid]["atoms"])
                if not cur:
                    continue
                if policy == "iso":
                    history_ids = []
                elif policy == "full":
                    history_ids = order[: position - 1]
                else:
                    history_ids = order[max(0, position - 1 - k) : position - 1]
                hist = set()
                for hid in history_ids:
                    if hid in atoms_map:
                        hist |= _atoms_exact(atoms_map[hid]["atoms"])
                coverage = len(cur & hist) / len(cur)

                mp = result.get("matched_points") or 0
                tp = result.get("total_points") or 0
                y = (mp / tp) if tp else float(result.get("reward") or 0.0)

                rows.append({
                    "model": model, "env": env, "k": k, "task_id": tid,
                    "reward": y, "coverage": coverage,
                    "n_steps": int(result.get("n_steps") or 0),
                    "prompt_tokens": int(result.get("max_prompt_input_tokens_seen") or 0),
                    "n_atoms_current": len(cur),
                    "cell": CELL_LABELS.get((model, env), f"{model}@{env}"),
                })
    return pd.DataFrame(rows)


def add_difficulty_baseline(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, e), sub in df.groupby(["model", "env"]):
        baseline = sub[sub["k"] == 0].groupby("task_id").agg(
            reward=("reward", "mean"),
            n_steps=("n_steps", "mean"),
            prompt_tokens=("prompt_tokens", "mean"),
        )
        if baseline.empty:
            continue
        q1, q2 = baseline["reward"].quantile(1/3), baseline["reward"].quantile(2/3)
        def _b(x):
            if x <= q1: return "hard"
            if x <= q2: return "mid"
            return "easy"
        sub = sub.copy()
        sub["difficulty_bin"] = sub["task_id"].map(baseline["reward"].apply(_b))
        sub["baseline_reward"] = sub["task_id"].map(baseline["reward"])
        sub["baseline_steps"] = sub["task_id"].map(baseline["n_steps"])
        sub["baseline_tokens"] = sub["task_id"].map(baseline["prompt_tokens"])
        sub["delta_reward"] = sub["reward"] - sub["baseline_reward"]
        sub["delta_steps"] = sub["n_steps"] - sub["baseline_steps"]
        sub["delta_tokens"] = sub["prompt_tokens"] - sub["baseline_tokens"]
        # Information density proxies
        sub["density"] = sub["coverage"] / np.log1p(sub["prompt_tokens"])
        sub["log_tokens"] = np.log1p(sub["prompt_tokens"])
        out.append(sub)
    return pd.concat(out, ignore_index=True)


# --- statistical methods ---

def spearman_clustered(df_sub, x_col, y_col, n_boot=300, seed=42):
    if len(df_sub) < 5 or df_sub[x_col].nunique() < 2:
        return None
    task_ids = df_sub["task_id"].unique()
    if len(task_ids) < 3:
        return None
    rho, _ = spearmanr(df_sub[x_col].to_numpy(), df_sub[y_col].to_numpy())
    if np.isnan(rho):
        return None
    rng = np.random.default_rng(seed)
    by_task = {tid: df_sub[df_sub["task_id"] == tid] for tid in task_ids}
    boot = []
    for _ in range(n_boot):
        sampled = rng.choice(task_ids, len(task_ids), replace=True)
        bdf = pd.concat([by_task[t] for t in sampled], ignore_index=True)
        if bdf[x_col].nunique() < 2:
            continue
        r, _ = spearmanr(bdf[x_col].to_numpy(), bdf[y_col].to_numpy())
        if not np.isnan(r):
            boot.append(r)
    if not boot:
        return rho, None, None, None
    arr = np.asarray(boot)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p = min(max(2 * min((arr <= 0).mean(), (arr >= 0).mean()),
                 1.0 / len(arr)), 1.0)
    return float(rho), float(lo), float(hi), float(p)


def mixed_ols(df_sub, x_col, y_col):
    if len(df_sub) < 10 or df_sub[x_col].nunique() < 2:
        return None
    if df_sub["task_id"].nunique() < 5:
        return None
    try:
        fit = smf.mixedlm(f"{y_col} ~ {x_col}", df_sub,
                          groups="task_id").fit(method="lbfgs", reml=True)
        return float(fit.fe_params.get(x_col, np.nan)), float(fit.pvalues.get(x_col, np.nan))
    except Exception:
        return None


def task_level_t_test(df_sub, x_col):
    """For Δ-variables: one-sample t-test on per-task means of x_col over k>0."""
    sub = df_sub[df_sub["k"] > 0]
    per_task = sub.groupby("task_id")[x_col].mean()
    if len(per_task) < 5:
        return None
    arr = per_task.to_numpy()
    t, p = ttest_1samp(arr, 0.0)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr))), float(p), len(arr)


def _stars(p):
    if p is None or pd.isna(p): return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search-root", type=Path, default=DEFAULT_SEARCH_ROOT)
    ap.add_argument("--atoms-file", type=Path, default=DEFAULT_ATOMS)
    ap.add_argument("--run-dirs", nargs="+", default=DEFAULT_RUN_DIRS)
    ap.add_argument("--out-csv", type=Path,
                    default=ROOT / "analysis" / "step_token_density.csv")
    ap.add_argument("--out-plot", type=Path,
                    default=ROOT / "analysis" / "step_token_density.png")
    args = ap.parse_args()

    atoms_map = json.loads(args.atoms_file.read_text(encoding="utf-8"))
    df = collect(args.search_root, atoms_map, args.run_dirs)
    df = add_difficulty_baseline(df)

    rows = []

    # Test 1: per-cell-difficulty Δsteps and Δtokens — are they non-zero?
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            if len(sub) < 5:
                continue
            for var in ["delta_steps", "delta_tokens"]:
                t = task_level_t_test(sub, var)
                if t is None:
                    continue
                mean, sem, p, n = t
                rows.append({
                    "cell": cell, "difficulty": diff,
                    "test": f"{var}_vs_zero", "method": "ttest",
                    "n": n, "stat": mean, "se": sem, "p": p,
                })

    # Test 2: within-task slopes — does Δreward predict from Δsteps, Δtokens, density?
    # Use all (task, k) including k=0
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            if len(sub) < 10:
                continue
            for x_col in ["n_steps", "prompt_tokens", "log_tokens", "density"]:
                m = mixed_ols(sub, x_col, "reward")
                if m is None:
                    continue
                beta, p = m
                rows.append({
                    "cell": cell, "difficulty": diff,
                    "test": f"reward~{x_col}", "method": "mixed",
                    "n": len(sub), "stat": beta, "se": None, "p": p,
                })

    sdf = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(args.out_csv, index=False)
    print(f"Wrote: {args.out_csv}\n")

    # Print: Δsteps and Δtokens per (cell, difficulty)
    print("=" * 92)
    print("H_step / H_token: are step count / prompt tokens systematically changed by k>0?")
    print("(Per-task mean over k>0, one-sample t-test against 0)")
    print("=" * 92)
    print(f"{'cell':<6} {'diff':<5} {'variable':<14} {'n':>4} {'mean Δ':>10}  "
          f"{'SEM':>8}  {'p':>9}  sig")
    print("-" * 92)
    for _, r in sdf[sdf["method"] == "ttest"].iterrows():
        var = r["test"].replace("_vs_zero", "")
        print(f"{r['cell']:<6} {r['difficulty']:<5} {var:<14} "
              f"{int(r['n']):>4} {r['stat']:>+10.3f}  "
              f"{r['se']:>8.3f}  {r['p']:>9.4f}  {_stars(r['p']):>3}")

    # Print: within-task slope of reward on each IV
    print("\n" + "=" * 92)
    print("Within-task: does reward correlate with n_steps / tokens / density?")
    print("(Mixed-effects fixed coef + Wald p)")
    print("=" * 92)
    print(f"{'cell':<6} {'diff':<5} {'IV':<18} {'n':>4} {'beta':>10}  {'p':>9}  sig")
    print("-" * 92)
    for _, r in sdf[sdf["method"] == "mixed"].iterrows():
        iv = r["test"].replace("reward~", "")
        print(f"{r['cell']:<6} {r['difficulty']:<5} {iv:<18} "
              f"{int(r['n']):>4} {r['stat']:>+10.4f}  {r['p']:>9.4f}  {_stars(r['p']):>3}")

    # Plot: 3 columns (Δsteps boxplots, Δtokens boxplots, density mixed-effects heatmap)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Top-left: Δsteps per (cell, difficulty) — boxplot
    ax = axes[0, 0]
    plot_data = []
    plot_labels = []
    plot_colors = []
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff) & (df["k"] > 0)]
            if len(sub) == 0: continue
            per_task = sub.groupby("task_id")["delta_steps"].mean().to_numpy()
            plot_data.append(per_task)
            plot_labels.append(f"{cell}\n{diff}")
            plot_colors.append(DIFF_COLOR[diff])
    bp = ax.boxplot(plot_data, labels=plot_labels, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], plot_colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Δ n_steps  (k>0 mean − k=0)")
    ax.set_title("H_step: per-task step-count change after adding history")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Top-right: Δtokens per (cell, difficulty) — boxplot, log scale
    ax = axes[0, 1]
    plot_data = []
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff) & (df["k"] > 0)]
            if len(sub) == 0: continue
            per_task = sub.groupby("task_id")["delta_tokens"].mean().to_numpy()
            plot_data.append(per_task)
    bp = ax.boxplot(plot_data, labels=plot_labels, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], plot_colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Δ prompt_tokens")
    ax.set_title("H_token: prompt-token growth after adding history")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Bottom-left: heatmap of mixed-effects β for each IV
    ax = axes[1, 0]
    iv_order = ["n_steps", "prompt_tokens", "log_tokens", "density"]
    pivot = (sdf[sdf["method"] == "mixed"]
             .assign(iv=lambda d: d["test"].str.replace("reward~", "", regex=False))
             .pivot(index=["cell", "difficulty"], columns="iv", values="stat")
             .reindex(columns=iv_order))
    pivot = pivot.reindex(index=[(c, d) for c in CELL_ORDER for d in DIFF_ORDER
                                  if (c, d) in pivot.index])
    p_pivot = (sdf[sdf["method"] == "mixed"]
               .assign(iv=lambda d: d["test"].str.replace("reward~", "", regex=False))
               .pivot(index=["cell", "difficulty"], columns="iv", values="p")
               .reindex(index=pivot.index, columns=iv_order))

    # Normalize each column independently for visual comparison
    norm_vals = pivot.copy()
    for col in pivot.columns:
        col_max = np.nanmax(np.abs(pivot[col]))
        if col_max > 0:
            norm_vals[col] = pivot[col] / col_max

    im = ax.imshow(norm_vals.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(iv_order)))
    ax.set_xticklabels(iv_order, rotation=20, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{c}·{d}" for c, d in pivot.index], fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iloc[i, j]; p = p_pivot.iloc[i, j]
            if pd.isna(v): continue
            star = _stars(p)
            ax.text(j, i, f"{v:+.3f}{star}",
                    ha="center", va="center", fontsize=8.5,
                    color="white" if abs(norm_vals.iloc[i, j]) > 0.5 else "black")
    ax.set_title("Mixed β: reward ~ IV (per col normalized for vis; * = p<0.05)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # Bottom-right: scatter — Δsteps vs Δreward, colored by difficulty
    ax = axes[1, 1]
    for diff in DIFF_ORDER:
        sub = df[(df["k"] > 0) & (df["difficulty_bin"] == diff)]
        if len(sub) == 0: continue
        per_task = sub.groupby("task_id").agg(
            ds=("delta_steps", "mean"),
            dr=("delta_reward", "mean"),
        )
        ax.scatter(per_task["ds"], per_task["dr"], s=18, alpha=0.4,
                   color=DIFF_COLOR[diff], label=diff, edgecolors="none")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("per-task mean Δ n_steps")
    ax.set_ylabel("per-task mean Δ reward")
    ax.set_title("Δsteps vs Δreward (per task)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle("Step / Token / Density analysis · within-task framework",
                 fontsize=12.5, y=0.995)
    fig.tight_layout()
    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_plot, bbox_inches="tight", dpi=140)
    plt.close(fig)
    print(f"\nWrote plot: {args.out_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
