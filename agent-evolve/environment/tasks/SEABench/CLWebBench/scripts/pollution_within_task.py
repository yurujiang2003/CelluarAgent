"""Within-task context-pollution → reward analysis.

Mirror of `coverage_within_task.py`, but uses a complementary atom-overlap
ratio. Where coverage measures *retrieval recall* (how much of the current
task's required knowledge is present in history), `relevance` measures
*retrieval precision* (how much of the history is actually relevant to the
current task). Its negation is interpretable as **context pollution**:

    coverage(C, H)   = |C ∩ H| / |C|     (transferable atoms only)
    relevance(C, H)  = |C ∩ H| / |H|     (transferable atoms only)
    pollution(C, H)  = 1 - relevance     (1 - precision)

The hypothesis is that on **easy** tasks, performance drops as in-context
history grows because pollution rises (lots of irrelevant atoms in context),
while coverage saturates quickly. On **hard** tasks, coverage matters more
than pollution because the agent benefits from any relevant atom present.

We test this with the same three statistical frames as the coverage script:

    Spearman   ρ(relevance, reward) with task-clustered bootstrap CI
    Mixed-OLS  reward ~ relevance + (1 | task_id)
    PerTaskOLS one-sample t-test on per-task slopes

Plus a **joint** mixed regression that puts coverage AND relevance side by
side, to test whether relevance carries an independent effect *after*
controlling for coverage:

    reward ~ coverage + relevance + (1 | task_id)

Difficulty bins (hard/mid/easy via ISO-baseline reward terciles) and
cell labels are reused from `coverage_within_task.py` so the grids align.

Outputs (under `analysis/`):
    pollution_data.csv                  — per (model, env, k, task_id) row
                                          with both coverage and relevance
                                          (set + multiset variants)
    pollution_within_task.csv           — per (cell, difficulty, method)
                                          stat / p / CI summary
    pollution_within_task.png           — 12-panel scatter + LOWESS
                                          (relevance-set as x-axis)
    pollution_within_task_heatmap.png   — 3 methods × 12 cells heatmap
    pollution_joint_summary.txt         — joint mixed-OLS coefficient
                                          tables (cov + relevance) per cell
                                          × difficulty
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from coverage_within_task import (  # noqa: E402
    CELL_LABELS,
    CELL_ORDER,
    DEFAULT_ATOMS,
    DEFAULT_RUN_DIRS,
    DEFAULT_SEARCH_ROOT,
    DIFF_COLOR,
    DIFF_ORDER,
    _atoms_exact,
    _stars,
    add_difficulty_bin,
    lowess_with_bootstrap,
    mixed_ols,
    per_task_slope,
    spearman_clustered,
)


# ----------------------------- data loading ----------------------------------

def collect_pollution(search_root: Path, atoms_map: dict,
                      run_dirs: list[str]) -> pd.DataFrame:
    """Walk sweep dirs and emit one row per (run, task instance) with both
    coverage AND relevance, in set and multiset variants.

    set-variant denominator/numerator dedupe atoms within history;
    multiset-variant counts every (kind, key) occurrence across history tasks.
    """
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
                cur_set = _atoms_exact(atoms_map[tid]["atoms"])
                if not cur_set:
                    continue
                if policy == "iso":
                    history_ids = []
                elif policy == "full":
                    history_ids = order[: position - 1]
                else:
                    history_ids = order[max(0, position - 1 - k) : position - 1]
                hist_set: set = set()
                hist_multi: list = []
                for hid in history_ids:
                    if hid not in atoms_map:
                        continue
                    a_list = _atoms_exact(atoms_map[hid]["atoms"])
                    hist_set |= a_list
                    hist_multi.extend(a_list)
                inter_set = cur_set & hist_set
                inter_multi = sum(1 for a in hist_multi if a in cur_set)

                # coverage = |C ∩ H| / |C| (matches existing definition)
                coverage = len(inter_set) / len(cur_set)
                # relevance (set):     |C ∩ H_set|   / |H_set|
                # relevance (multi):   sum1[a∈C in multi] / |H_multi|
                relevance_set = (len(inter_set) / len(hist_set)) if hist_set else 0.0
                relevance_multi = (inter_multi / len(hist_multi)) if hist_multi else 0.0

                mp = result.get("matched_points") or 0
                tp = result.get("total_points") or 0
                y = (mp / tp) if tp else float(result.get("reward") or 0.0)
                rows.append({
                    "model": model, "env": env, "k": k, "task_id": tid,
                    "reward": y,
                    "coverage": coverage,
                    "relevance_set": relevance_set,
                    "relevance_multiset": relevance_multi,
                    "pollution_set": (1.0 - relevance_set) if hist_set else 0.0,
                    "pollution_multiset": (1.0 - relevance_multi) if hist_multi else 0.0,
                    "n_atoms_current": len(cur_set),
                    "n_atoms_history_set": len(hist_set),
                    "n_atoms_history_multi": len(hist_multi),
                    "history_empty": int(not hist_set),
                    "cell": CELL_LABELS.get((model, env), f"{model}@{env}"),
                })
    return pd.DataFrame(rows)


# ----------------------------- joint regression ------------------------------

def joint_mixed_ols(df_sub, y_col="reward",
                    x_cols=("coverage", "relevance_set")):
    """Fit reward ~ x1 + x2 + (1 | task_id). Returns (fit, df_used) or None."""
    if len(df_sub) < 10 or df_sub["task_id"].nunique() < 5:
        return None
    needed_var = all(df_sub[c].nunique() >= 2 for c in x_cols)
    if not needed_var:
        return None
    formula = f"{y_col} ~ " + " + ".join(x_cols)
    try:
        fit = smf.mixedlm(formula, df_sub, groups="task_id") \
                 .fit(method="lbfgs", reml=True)
        return fit
    except Exception:
        return None


def write_joint_summary(df: pd.DataFrame, out_path: Path) -> None:
    lines = ["Joint mixed-effects OLS: reward ~ coverage + relevance_set + (1|task_id)",
             "Per (cell × difficulty) cell. Filters: history_empty == 0 (i.e. k > 0).",
             "=" * 90, ""]
    df_active = df[df["history_empty"] == 0]
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df_active[(df_active["cell"] == cell) &
                            (df_active["difficulty_bin"] == diff)]
            n_obs, n_task = len(sub), sub["task_id"].nunique()
            header = f"{cell} · {diff}  (n_obs={n_obs}, n_task={n_task})"
            lines.append(header)
            lines.append("-" * len(header))
            if n_obs < 10:
                lines.append("  (too few observations — skipped)")
                lines.append("")
                continue
            fit = joint_mixed_ols(sub)
            if fit is None:
                lines.append("  (regression failed to fit)")
                lines.append("")
                continue
            for var in ["coverage", "relevance_set", "Intercept"]:
                if var in fit.fe_params.index:
                    beta = fit.fe_params[var]
                    se = fit.bse.get(var, np.nan)
                    p = fit.pvalues.get(var, np.nan)
                    star = _stars(p)
                    lines.append(
                        f"  {var:<14} β={beta:+.4f}  SE={se:.4f}  "
                        f"p={p:.4f}{('  ' + star) if star else ''}"
                    )
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------- plotting --------------------------------------

def _setup_grid(figsize=(13.5, 11.5)):
    fig, axes = plt.subplots(len(CELL_ORDER), len(DIFF_ORDER),
                             figsize=figsize, sharex=True, sharey=True)
    return fig, axes


def _label_axes(ax, r, c, cell, diff, n, x_label):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    if r == 0:
        ax.set_title(f"{cell} · {diff}", fontsize=10.5)
    if c == 0:
        ax.set_ylabel(f"{cell}\nreward", fontsize=10)
    if r == len(CELL_ORDER) - 1:
        ax.set_xlabel(x_label, fontsize=10)
    if n > 0:
        ax.text(0.97, 0.04, f"n={n}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5, color="dimgray")


def _annotate_box(ax, lines, color="lightgray"):
    ax.text(0.04, 0.97, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=color, alpha=0.9, linewidth=0.6))


def figure_combined(df, sp_results, mx_results, ts_results,
                    out_path, x_col="relevance_set"):
    """12-panel scatter + LOWESS overlaid with three statistical results."""
    x_label = ("relevance  =  |C ∩ H| / |H|"
               if x_col == "relevance_set"
               else "relevance (multiset)")
    fig, axes = _setup_grid(figsize=(14, 12))
    for r, cell in enumerate(CELL_ORDER):
        for c, diff in enumerate(DIFF_ORDER):
            ax = axes[r, c]
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            n = len(sub)
            if n < 5:
                ax.text(0.5, 0.5, f"n={n}\n(too few)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="gray")
                _label_axes(ax, r, c, cell, diff, 0, x_label)
                continue
            color = DIFF_COLOR[diff]
            ax.scatter(sub[x_col], sub["reward"], s=12, alpha=0.25,
                       color=color, edgecolors="none")
            res = lowess_with_bootstrap(sub[x_col].to_numpy(),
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
            _label_axes(ax, r, c, cell, diff, n, x_label)
    fig.suptitle("Within-task relevance → reward · scatter + LOWESS (95% CI)\n"
                 "Spearman (rank, task-clustered bootstrap) · "
                 "Mixed-effects (reward ~ relevance + (1|task_id)) · "
                 "PerTask (slope t-test)",
                 fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


def heatmap_figure(sdf: pd.DataFrame, out_path: Path) -> None:
    method_order = ["spearman", "mixed", "per_task"]
    pivot = sdf.pivot(index=["cell", "difficulty"], columns="method",
                      values="stat").reindex(columns=method_order)
    pivot = pivot.reindex(index=[(c, d) for c in CELL_ORDER for d in DIFF_ORDER
                                  if (c, d) in pivot.index])
    p_pivot = sdf.pivot(index=["cell", "difficulty"], columns="method",
                        values="p").reindex(index=pivot.index,
                                              columns=pivot.columns)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    vmax = max(0.5, np.nanmax(np.abs(pivot.values)))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   aspect="auto")
    ax.set_xticks(range(len(method_order)))
    ax.set_xticklabels(["Spearman ρ", "Mixed β", "PerTask β"], fontsize=10.5)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{c} · {d}" for c, d in pivot.index], fontsize=10)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iloc[i, j]
            p = p_pivot.iloc[i, j]
            if pd.isna(v):
                continue
            ax.text(j, i, f"{v:+.2f}{_stars(p)}",
                    ha="center", va="center", fontsize=9.5,
                    color="white" if abs(v) > vmax * 0.5 else "black")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02).set_label("statistic")
    ax.set_title("Within-task relevance → reward summary\n"
                 "* p<0.05  ** p<0.01  *** p<0.001",
                 fontsize=11, pad=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)


# ----------------------------- driver ----------------------------------------

def _run_three_methods(df: pd.DataFrame, x_col: str):
    sp_results, mx_results, ts_results = {}, {}, {}
    rows = []
    for cell in CELL_ORDER:
        for diff in DIFF_ORDER:
            sub = df[(df["cell"] == cell) & (df["difficulty_bin"] == diff)]
            if len(sub) < 5:
                continue
            sp = spearman_clustered(sub, x_col=x_col)
            mx = mixed_ols(sub, x_col=x_col)
            ts = per_task_slope(sub, x_col=x_col)
            sp_results[(cell, diff)] = sp
            mx_results[(cell, diff)] = mx
            ts_results[(cell, diff)] = ts
            n_obs, n_task = len(sub), sub["task_id"].nunique()
            if sp:
                rows.append({"cell": cell, "difficulty": diff,
                             "method": "spearman", "x": x_col,
                             "n_obs": n_obs, "n_task": n_task,
                             "stat": sp[0], "ci_lo": sp[1], "ci_hi": sp[2],
                             "p": sp[3]})
            if mx:
                rows.append({"cell": cell, "difficulty": diff,
                             "method": "mixed", "x": x_col,
                             "n_obs": n_obs, "n_task": n_task,
                             "stat": mx[0], "ci_lo": None, "ci_hi": None,
                             "p": mx[1]})
            if ts:
                rows.append({"cell": cell, "difficulty": diff,
                             "method": "per_task", "x": x_col,
                             "n_obs": n_obs, "n_task": ts[2],
                             "stat": ts[0], "ci_lo": None, "ci_hi": None,
                             "p": ts[1]})
    return sp_results, mx_results, ts_results, rows


def _print_summary(sdf: pd.DataFrame, x_col: str) -> None:
    print("=" * 90)
    print(f"Within-task {x_col} → reward · 3 statistical frames")
    print("=" * 90)
    print(f"{'cell':<6} {'diff':<5} {'method':<10} {'n_obs':>6} {'n_task':>6} "
          f"{'stat':>8}  {'p':>9}  sig")
    print("-" * 90)
    for _, r in sdf.iterrows():
        print(f"{r['cell']:<6} {r['difficulty']:<5} {r['method']:<10} "
              f"{int(r['n_obs']):>6} {int(r['n_task']):>6} "
              f"{r['stat']:>+8.3f}  {r['p']:>9.4f}  {_stars(r['p']):>3}")
    print("\nSignificance summary per method:")
    for m in ["spearman", "mixed", "per_task"]:
        s = sdf[sdf["method"] == m]
        n_pos = ((s["stat"] > 0) & (s["p"] < 0.05)).sum()
        n_neg = ((s["stat"] < 0) & (s["p"] < 0.05)).sum()
        n_total = len(s)
        print(f"  {m:<10}  positive sig: {n_pos}/{n_total}  "
              f"negative sig: {n_neg}/{n_total}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search-root", type=Path, default=DEFAULT_SEARCH_ROOT)
    ap.add_argument("--atoms-file", type=Path, default=DEFAULT_ATOMS)
    ap.add_argument("--run-dirs", nargs="+", default=DEFAULT_RUN_DIRS)
    ap.add_argument("--out-data-csv", type=Path,
                    default=ROOT / "analysis" / "pollution_data.csv")
    ap.add_argument("--out-csv", type=Path,
                    default=ROOT / "analysis" / "pollution_within_task.csv")
    ap.add_argument("--out-plot", type=Path,
                    default=ROOT / "analysis" / "pollution_within_task.png")
    ap.add_argument("--out-plot-multiset", type=Path,
                    default=ROOT / "analysis" / "pollution_within_task_multiset.png",
                    help="Robustness check using multiset-based relevance.")
    ap.add_argument("--out-heatmap", type=Path,
                    default=ROOT / "analysis" / "pollution_within_task_heatmap.png")
    ap.add_argument("--out-joint-summary", type=Path,
                    default=ROOT / "analysis" / "pollution_joint_summary.txt")
    args = ap.parse_args()

    atoms_map = json.loads(args.atoms_file.read_text(encoding="utf-8"))
    df = collect_pollution(args.search_root, atoms_map, args.run_dirs)
    df = add_difficulty_bin(df)
    args.out_data_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_data_csv, index=False)
    print(f"Wrote raw data: {args.out_data_csv}  "
          f"(n_rows={len(df)}, n_with_history={(df['history_empty']==0).sum()})\n")

    # Set-variant headline. Filter to k>0 rows: relevance is undefined when H is empty.
    df_active = df[df["history_empty"] == 0].copy()
    print(f"[set-variant] active rows (k>0): n={len(df_active)}\n")

    sp_set, mx_set, ts_set, rows_set = _run_three_methods(df_active, "relevance_set")
    sdf_set = pd.DataFrame(rows_set)
    sdf_set.to_csv(args.out_csv, index=False)
    print(f"Wrote summary: {args.out_csv}\n")
    _print_summary(sdf_set, "relevance_set")

    figure_combined(df_active, sp_set, mx_set, ts_set, args.out_plot,
                    x_col="relevance_set")
    print(f"\nWrote scatter figure: {args.out_plot}")
    heatmap_figure(sdf_set, args.out_heatmap)
    print(f"Wrote heatmap:        {args.out_heatmap}")

    # Multiset-variant robustness figure (no separate CSV).
    print("\n" + "-" * 70)
    print("Multiset robustness check (relevance_multiset = "
          "Σ_h 1[a∈C] / |H_multi|):")
    sp_mu, mx_mu, ts_mu, _ = _run_three_methods(df_active, "relevance_multiset")
    figure_combined(df_active, sp_mu, mx_mu, ts_mu, args.out_plot_multiset,
                    x_col="relevance_multiset")
    print(f"Wrote multiset figure: {args.out_plot_multiset}")

    # Joint regression: does relevance retain effect after controlling for coverage?
    write_joint_summary(df, args.out_joint_summary)
    print(f"Wrote joint regression summary: {args.out_joint_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
