"""Within-task coverage→reward analysis (consolidated).

The within-task slope of reward on coverage, tested 3 ways:

    Spearman   ρ(coverage, reward) with task-clustered bootstrap CI.
               k=0 points are KEPT (each contributes (cov=0, reward=baseline)
               which anchors the per-task slope; dropping these kills the signal).

    Mixed-OLS  reward ~ coverage + (1 | task_id)
               Each task gets its own random intercept (≈ its k=0 reward).
               Fixed-effect on coverage = within-task slope (shrinkage is mild
               with 3-4 obs per task, so ≈ standard within-task OLS).

    PerTaskOLS For each task, fit reward = a + b·coverage on its 3-4 k points.
               One-sample t-test on the resulting slopes {b_i}.

Coverage definition (binary transferable atom presence, exact (kind, key) match):
    coverage(task, k) = |{a ∈ C : a appears in any history task}| / |C|

Outputs:
    analysis/coverage_within_task.csv   (per cell × difficulty × method)
    analysis/coverage_within_task.png   (12-panel scatter + LOWESS + stats)
    analysis/coverage_within_task_heatmap.png   (3 methods × 11 cells)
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
from statsmodels.nonparametric.smoothers_lowess import lowess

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
CELL_TITLES = {
    "C_GC": "C_GC: Gemini × CorpDesk",
    "C_QC": "C_QC: Qwen × CorpDesk",
    "S_GS": "S_GS: Gemini × Shopping",
    "S_QS": "S_QS: Qwen × Shopping",
}
CELL_ORDER = ["C_GC", "C_QC", "S_GS", "S_QS"]
DIFF_ORDER = ["hard", "mid", "easy"]
DIFF_COLOR = {"hard": "tab:blue", "mid": "tab:gray", "easy": "tab:red"}


# ----------------------------- data loading -----------------------------------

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
                    "n_atoms_current": len(cur),
                    "cell": CELL_LABELS.get((model, env), f"{model}@{env}"),
                })
    return pd.DataFrame(rows)


def add_difficulty_bin(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, e), sub in df.groupby(["model", "env"]):
        baseline = sub[sub["k"] == 0].groupby("task_id")["reward"].mean()
        if baseline.empty:
            continue
        q1, q2 = baseline.quantile(1/3), baseline.quantile(2/3)
        def _b(x):
            if x <= q1: return "hard"
            if x <= q2: return "mid"
            return "easy"
        sub = sub.copy()
        sub["difficulty_bin"] = sub["task_id"].map(baseline.apply(_b))
        sub["baseline_reward"] = sub["task_id"].map(baseline)
        out.append(sub)
    return pd.concat(out, ignore_index=True)


# ----------------------------- statistical methods ----------------------------

def spearman_clustered(df_sub, x_col="coverage", y_col="reward",
                       n_boot=500, seed=42):
    """Spearman ρ + task-clustered bootstrap 95% CI + bootstrap p.
    KEEPS k=0 in the input — caller must not filter."""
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


def mixed_ols(df_sub, x_col="coverage", y_col="reward"):
    """reward ~ coverage + (1 | task_id). Returns (β, p, intercept, se, per_task_intercept)."""
    if len(df_sub) < 10 or df_sub[x_col].nunique() < 2:
        return None
    if df_sub["task_id"].nunique() < 5:
        return None
    try:
        fit = smf.mixedlm(f"{y_col} ~ {x_col}", df_sub,
                          groups="task_id").fit(method="lbfgs", reml=True)
        beta = float(fit.fe_params.get(x_col, np.nan))
        intercept = float(fit.fe_params.get("Intercept", np.nan))
        p = float(fit.pvalues.get(x_col, np.nan))
        se = float(fit.bse.get(x_col, np.nan))
        re = fit.random_effects   # dict: task_id → Series with the random intercept
        per_task_intercept = {tid: intercept + float(v.iloc[0]) for tid, v in re.items()}
        return beta, p, intercept, se, per_task_intercept
    except Exception:
        return None


def per_task_slope(df_sub, x_col="coverage", y_col="reward"):
    """Per-task OLS slope, then one-sample t-test on slopes."""
    slopes = []
    for tid, g in df_sub.groupby("task_id"):
        if g[x_col].nunique() < 2 or len(g) < 2:
            continue
        x = g[x_col].to_numpy()
        y = g[y_col].to_numpy()
        m, _ = np.polyfit(x, y, 1)
        slopes.append(m)
    if len(slopes) < 5:
        return None
    arr = np.asarray(slopes)
    t, p = ttest_1samp(arr, 0.0)
    return float(np.mean(arr)), float(p), len(arr)


# ----------------------------- plotting ---------------------------------------

def lowess_with_bootstrap(x, y, n_boot=200, frac=0.5, n_grid=80, seed=42):
    if len(x) < 5:
        return None
    rng = np.random.default_rng(seed)
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.min() == x_arr.max():
        return None
    grid = np.linspace(x_arr.min(), x_arr.max(), n_grid)
    try:
        main = lowess(y_arr, x_arr, frac=frac, return_sorted=True)
    except Exception:
        return None
    main_g = np.interp(grid, main[:, 0], main[:, 1])
    boot = np.full((n_boot, n_grid), np.nan)
    n = len(x_arr)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        bx, by = x_arr[idx], y_arr[idx]
        if bx.min() == bx.max():
            continue
        try:
            sm = lowess(by, bx, frac=frac, return_sorted=True)
            boot[b] = np.interp(grid, sm[:, 0], sm[:, 1])
        except Exception:
            continue
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)
    return grid, main_g, lo, hi


def _stars(p):
    if p is None or pd.isna(p):
        return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def _setup_grid(figsize=(13.5, 11.5)):
    fig, axes = plt.subplots(len(CELL_ORDER), len(DIFF_ORDER),
                             figsize=figsize, sharex=True, sharey=True)
    return fig, axes


def _label_axes(ax, r, c, cell, diff, n):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    if r == 0: ax.set_title(f"{cell} · {diff}", fontsize=10.5)
    if c == 0: ax.set_ylabel(f"{cell}\nreward", fontsize=10)
    if r == len(CELL_ORDER) - 1:
        ax.set_xlabel("coverage  =  |C ∩ H| / |C|", fontsize=10)
    if n > 0:
        ax.text(0.97, 0.04, f"n={n}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5, color="dimgray")


def _annotate_box(ax, lines, color="lightgray"):
    ax.text(0.04, 0.97, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=color, alpha=0.9, linewidth=0.6))


def figure_spearman(df, sp_results, out_path):
    """Per-panel: scatter + LOWESS with 95% bootstrap band + Spearman ρ + CI + p_boot."""
    fig, axes = _setup_grid()
    for r, cell in enumerate(CELL_ORDER):
        for c, diff in enumerate(DIFF_ORDER):
            ax = axes[r, c]
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            n = len(sub)
            if n < 5:
                ax.text(0.5, 0.5, f"n={n}\n(too few)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="gray")
                _label_axes(ax, r, c, cell, diff, 0)
                continue
            color = DIFF_COLOR[diff]
            ax.scatter(sub["coverage"], sub["reward"], s=12, alpha=0.25,
                       color=color, edgecolors="none")
            res = lowess_with_bootstrap(sub["coverage"].to_numpy(),
                                        sub["reward"].to_numpy(), frac=0.5)
            if res is not None:
                grid, mid, lo, hi = res
                ax.plot(grid, mid, color=color, linewidth=2.4)
                ax.fill_between(grid, lo, hi, color=color, alpha=0.2)
            sp = sp_results.get((cell, diff))
            if sp:
                rho, lo_, hi_, p = sp
                _annotate_box(ax, [
                    f"Spearman ρ = {rho:+.2f} {_stars(p)}",
                    f"95% CI [{lo_:+.2f}, {hi_:+.2f}]",
                    f"p_boot = {p:.3f}",
                ])
            _label_axes(ax, r, c, cell, diff, n)
    fig.suptitle("Within-task coverage → reward · Spearman ρ\n"
                 "Scatter + LOWESS (95% bootstrap band) · "
                 "ρ with task-clustered bootstrap CI",
                 fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def figure_mixed_ols(df, mx_results, out_path):
    """Per-panel: scatter (faded) + per-task within-task slope lines (faded) +
    fixed-effect line (bold) with ±1.96·SE band + β annotation."""
    fig, axes = _setup_grid()
    for r, cell in enumerate(CELL_ORDER):
        for c, diff in enumerate(DIFF_ORDER):
            ax = axes[r, c]
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            n = len(sub)
            if n < 5:
                ax.text(0.5, 0.5, f"n={n}\n(too few)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="gray")
                _label_axes(ax, r, c, cell, diff, 0)
                continue
            color = DIFF_COLOR[diff]
            ax.scatter(sub["coverage"], sub["reward"], s=10, alpha=0.18,
                       color=color, edgecolors="none", zorder=1)
            mx = mx_results.get((cell, diff))
            if mx is not None:
                beta, p, intercept, se, per_task_int = mx
                # Per-task lines: each task draws (intercept + β·cov_min) → (intercept + β·cov_max)
                for tid, ic in per_task_int.items():
                    g = sub[sub["task_id"] == tid]
                    if g.empty:
                        continue
                    xmin, xmax = g["coverage"].min(), g["coverage"].max()
                    if xmax == xmin:
                        continue
                    xs = np.array([xmin, xmax])
                    ys = ic + beta * xs
                    ax.plot(xs, ys, color=color, alpha=0.20, linewidth=0.6, zorder=2)
                # Fixed-effect prediction line
                xs_full = np.array([0.0, 1.0])
                ys_mid = intercept + beta * xs_full
                ax.plot(xs_full, ys_mid, color="black", linewidth=2.4, zorder=4)
                ys_lo = intercept + (beta - 1.96 * se) * xs_full
                ys_hi = intercept + (beta + 1.96 * se) * xs_full
                ax.fill_between(xs_full, ys_lo, ys_hi, color="black",
                                alpha=0.12, zorder=3)
                _annotate_box(ax, [
                    f"Mixed β = {beta:+.3f} {_stars(p)}",
                    f"SE      = {se:.3f}",
                    f"p (Wald)= {p:.4f}",
                ])
            _label_axes(ax, r, c, cell, diff, n)
    fig.suptitle("Within-task coverage → reward · Mixed-effects OLS\n"
                 "Thin lines: per-task within-task slopes (random intercepts) · "
                 "Bold line: fixed-effect β with ±1.96·SE band",
                 fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def figure_combined(df, sp_results, mx_results, ts_results, out_path):
    """All three methods overlaid on each panel — useful as a one-shot summary."""
    fig, axes = _setup_grid(figsize=(14, 12))
    for r, cell in enumerate(CELL_ORDER):
        for c, diff in enumerate(DIFF_ORDER):
            ax = axes[r, c]
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            n = len(sub)
            if n < 5:
                ax.text(0.5, 0.5, f"n={n}\n(too few)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="gray")
                _label_axes(ax, r, c, cell, diff, 0)
                continue
            color = DIFF_COLOR[diff]
            ax.scatter(sub["coverage"], sub["reward"], s=12, alpha=0.25,
                       color=color, edgecolors="none")
            res = lowess_with_bootstrap(sub["coverage"].to_numpy(),
                                        sub["reward"].to_numpy(), frac=0.5)
            if res is not None:
                grid, mid, lo, hi = res
                ax.plot(grid, mid, color=color, linewidth=2.2)
                ax.fill_between(grid, lo, hi, color=color, alpha=0.2)
            sp = sp_results.get((cell, diff))
            mx = mx_results.get((cell, diff))
            ts = ts_results.get((cell, diff))
            lines = []
            if sp:
                rho, _, _, p = sp
                lines.append(f"Spearman ρ={rho:+.2f} p={p:.3f}{_stars(p)}")
            if mx:
                beta, p, *_ = mx
                lines.append(f"Mixed   β={beta:+.2f} p={p:.4f}{_stars(p)}")
            if ts:
                m, p, _ = ts
                lines.append(f"PerTask β={m:+.2f} p={p:.4f}{_stars(p)}")
            if lines:
                _annotate_box(ax, lines)
            _label_axes(ax, r, c, cell, diff, n)
    fig.suptitle("Within-task coverage → reward · scatter + LOWESS (95% CI)\n"
                 "Spearman (rank, task-clustered bootstrap) · "
                 "Mixed-effects (reward ~ coverage + (1|task_id)) · PerTask (slope t-test)",
                 fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def heatmap_figure(sdf, out_path):
    method_order = ["spearman", "mixed", "per_task"]
    pivot = sdf.pivot(index=["cell", "difficulty"], columns="method", values="stat") \
               .reindex(columns=method_order)
    pivot = pivot.reindex(index=[(c, d) for c in CELL_ORDER for d in DIFF_ORDER
                                  if (c, d) in pivot.index])
    p_pivot = sdf.pivot(index=["cell", "difficulty"], columns="method", values="p") \
                 .reindex(index=pivot.index, columns=pivot.columns)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    vmax = max(0.5, np.nanmax(np.abs(pivot.values)))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(method_order)))
    ax.set_xticklabels(["Spearman ρ", "Mixed β", "PerTask β"], fontsize=10.5)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{c} · {d}" for c, d in pivot.index], fontsize=10)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iloc[i, j]; p = p_pivot.iloc[i, j]
            if pd.isna(v): continue
            ax.text(j, i, f"{v:+.2f}{_stars(p)}",
                    ha="center", va="center", fontsize=9.5,
                    color="white" if abs(v) > vmax * 0.5 else "black")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02).set_label("statistic")
    ax.set_title("Within-task coverage → reward summary\n"
                 "* p<0.05  ** p<0.01  *** p<0.001",
                 fontsize=11, pad=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


# ----------------------------- driver ----------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search-root", type=Path, default=DEFAULT_SEARCH_ROOT)
    ap.add_argument("--atoms-file", type=Path, default=DEFAULT_ATOMS)
    ap.add_argument("--run-dirs", nargs="+", default=DEFAULT_RUN_DIRS)
    ap.add_argument("--out-csv", type=Path,
                    default=ROOT / "analysis" / "coverage_within_task.csv")
    ap.add_argument("--out-data-csv", type=Path,
                    default=ROOT / "analysis" / "coverage_data.csv")
    ap.add_argument("--out-plot-combined", type=Path,
                    default=ROOT / "analysis" / "coverage_within_task.png",
                    help="3-method overlay figure (Spearman + Mixed + PerTask).")
    ap.add_argument("--out-plot-spearman", type=Path,
                    default=ROOT / "analysis" / "coverage_spearman.png",
                    help="Spearman-only figure: scatter + LOWESS + ρ/CI/p.")
    ap.add_argument("--out-plot-mixed", type=Path,
                    default=ROOT / "analysis" / "coverage_mixed_ols.png",
                    help="Mixed-OLS-only figure: per-task lines + fixed-effect slope + β/SE.")
    ap.add_argument("--out-heatmap", type=Path,
                    default=ROOT / "analysis" / "coverage_within_task_heatmap.png")
    args = ap.parse_args()

    atoms_map = json.loads(args.atoms_file.read_text(encoding="utf-8"))
    df = collect(args.search_root, atoms_map, args.run_dirs)
    df = add_difficulty_bin(df)
    args.out_data_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_data_csv, index=False)
    print(f"Wrote raw data: {args.out_data_csv}  (n={len(df)})\n")

    sp_results, mx_results, ts_results = {}, {}, {}
    rows = []
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            if len(sub) < 5:
                continue
            sp = spearman_clustered(sub)
            mx = mixed_ols(sub)
            ts = per_task_slope(sub)
            sp_results[(cell, diff)] = sp
            mx_results[(cell, diff)] = mx
            ts_results[(cell, diff)] = ts
            n_obs = len(sub); n_task = sub["task_id"].nunique()
            if sp:
                rows.append({"cell": cell, "difficulty": diff,
                             "method": "spearman", "n_obs": n_obs,
                             "n_task": n_task, "stat": sp[0],
                             "ci_lo": sp[1], "ci_hi": sp[2], "p": sp[3]})
            if mx:
                # mx = (beta, p, intercept, se, per_task_intercept)
                rows.append({"cell": cell, "difficulty": diff,
                             "method": "mixed", "n_obs": n_obs,
                             "n_task": n_task, "stat": mx[0],
                             "ci_lo": None, "ci_hi": None, "p": mx[1]})
            if ts:
                rows.append({"cell": cell, "difficulty": diff,
                             "method": "per_task", "n_obs": n_obs,
                             "n_task": ts[2], "stat": ts[0],
                             "ci_lo": None, "ci_hi": None, "p": ts[1]})

    sdf = pd.DataFrame(rows)
    sdf.to_csv(args.out_csv, index=False)
    print(f"Wrote summary: {args.out_csv}\n")

    # Pretty print
    print("=" * 90)
    print("Within-task coverage → reward · 3 statistical frames")
    print("=" * 90)
    print(f"{'cell':<6} {'diff':<5} {'method':<10} {'n_obs':>6} {'n_task':>6} "
          f"{'stat':>8}  {'p':>9}  sig")
    print("-" * 90)
    for _, r in sdf.iterrows():
        print(f"{r['cell']:<6} {r['difficulty']:<5} {r['method']:<10} "
              f"{int(r['n_obs']):>6} {int(r['n_task']):>6} "
              f"{r['stat']:>+8.3f}  {r['p']:>9.4f}  {_stars(r['p']):>3}")

    # Significance summary
    print("\nSignificance summary per method:")
    for m in ["spearman", "mixed", "per_task"]:
        s = sdf[sdf["method"] == m]
        n_pos = ((s["stat"] > 0) & (s["p"] < 0.05)).sum()
        n_neg = ((s["stat"] < 0) & (s["p"] < 0.05)).sum()
        n_total = len(s)
        print(f"  {m:<10}  positive sig: {n_pos}/{n_total}  "
              f"negative sig: {n_neg}/{n_total}")

    figure_combined(df, sp_results, mx_results, ts_results, args.out_plot_combined)
    print(f"\nWrote combined figure:  {args.out_plot_combined}")
    figure_spearman(df, sp_results, args.out_plot_spearman)
    print(f"Wrote Spearman figure:  {args.out_plot_spearman}")
    figure_mixed_ols(df, mx_results, args.out_plot_mixed)
    print(f"Wrote Mixed-OLS figure: {args.out_plot_mixed}")
    heatmap_figure(sdf, args.out_heatmap)
    print(f"Wrote heatmap:          {args.out_heatmap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
