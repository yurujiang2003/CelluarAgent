"""Per-task trajectory plot, no binning.

Builds on the raw scatter (saturation_scatter_plot.py): for every task,
takes its full sequence of observations across all k conditions
(k=0, k=15, k=30 for Gemini; k=0, k=10, k=20, k=30 for Qwen-CorpDesk),
sorts by k, and draws a polyline through the (frac_exact_covered, fractional_reward)
points. The scatter underneath stays as visual context.

3 panels (hard / mid / easy). Lines colored by cell, OR optionally by
the sign of the task's overall lift (high_frac − baseline) — pick whichever
view is more legible.

This visualization is **bin-free**: each line is the actual trajectory of
a single task as the agent's history grows, plotted in (coverage, reward) space.

Outputs:
    analysis/saturation_per_task_trajectories.png        (3-panel, lines colored by cell)
    analysis/saturation_per_task_trajectories_signed.png (3-panel, lines colored green/red by net lift)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    ("google/gemini-3-flash-preview", "corpdesk"): "C_GC (gemini @ corpdesk)",
    ("qwen/qwen3.5-35b-a3b",          "corpdesk"): "C_QC (qwen @ corpdesk)",
    ("google/gemini-3-flash-preview", "shopping"): "S_GS (gemini @ shopping)",
    ("qwen/qwen3.5-35b-a3b",          "shopping"): "S_QS (qwen @ shopping)",
}
CELL_COLORS = {
    "C_GC (gemini @ corpdesk)": "#1f77b4",
    "C_QC (qwen @ corpdesk)":   "#ff7f0e",
    "S_GS (gemini @ shopping)": "#2ca02c",
    "S_QS (qwen @ shopping)":   "#d62728",
}


def _atoms_exact(atoms: list) -> set[tuple[str, str]]:
    return {
        (a[0], a[1])
        for a in atoms
        if isinstance(a, list) and len(a) >= 2 and (len(a) < 3 or a[2] == "semantic")
    }


def collect(search_root: Path, atoms_map: dict, run_dirs: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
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
                frac = len(cur & hist) / len(cur) if cur else 0.0
                mp = result.get("matched_points") or 0
                tp = result.get("total_points") or 0
                y = (mp / tp) if tp else float(result.get("reward") or 0.0)
                rows.append({
                    "model": model, "env": env, "k": k, "task_id": tid,
                    "fractional_reward": y, "frac_exact_covered": frac,
                    "cell": CELL_LABELS.get((model, env), f"{model}@{env}"),
                })
    return pd.DataFrame(rows)


def add_difficulty_bin(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, e), sub in df.groupby(["model", "env"]):
        base = sub[sub["k"] == 0].groupby("task_id")["fractional_reward"].mean()
        if base.empty:
            continue
        q1, q2 = base.quantile(1 / 3), base.quantile(2 / 3)
        def _b(x):
            if x <= q1: return "hard"
            if x <= q2: return "mid"
            return "easy"
        sub = sub.copy()
        sub["difficulty_bin"] = sub["task_id"].map(base.apply(_b))
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def _plot_panel(
    ax, sub: pd.DataFrame, *, color_mode: str, dbin: str, jitter_seed: int = 0
) -> None:
    """Draw a single panel: scatter + per-task polylines.

    color_mode = "cell"   → line colored by cell (4 colors)
    color_mode = "signed" → line colored green if net lift > 0, red if < 0
    """
    rng = np.random.default_rng(jitter_seed)

    # Scatter underneath
    for cell, sg in sub.groupby("cell"):
        x = sg["frac_exact_covered"].to_numpy() + rng.uniform(-0.005, 0.005, size=len(sg))
        y = sg["fractional_reward"].to_numpy() + rng.uniform(-0.005, 0.005, size=len(sg))
        ax.scatter(x, y, color=CELL_COLORS.get(cell, "gray"),
                   alpha=0.20, s=10, edgecolors="none", zorder=2)

    # Per-task polylines
    n_lines = 0
    for (cell, tid), sg in sub.groupby(["cell", "task_id"]):
        if len(sg) < 2:
            continue
        sg = sg.sort_values("k")
        xs = sg["frac_exact_covered"].to_numpy()
        ys = sg["fractional_reward"].to_numpy()
        if color_mode == "cell":
            line_color = CELL_COLORS.get(cell, "gray")
        else:
            # net lift = last (highest k) − first (k=0)
            net = ys[-1] - ys[0]
            line_color = "tab:green" if net > 0 else ("tab:red" if net < 0 else "gray")
        ax.plot(xs, ys, color=line_color, alpha=0.30, linewidth=0.7, zorder=3)
        n_lines += 1

    # Mean trajectory: use median frac and median y at each k
    # Aggregate across all cells (we want an overall trajectory)
    mean_traj = sub.groupby("k").agg(
        x=("frac_exact_covered", "mean"),
        y=("fractional_reward", "mean"),
    ).reset_index().sort_values("k")
    ax.plot(mean_traj["x"], mean_traj["y"],
            color="black", linewidth=2.5, marker="o", markersize=7,
            zorder=10, label=f"mean trajectory (n_lines={n_lines})")

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("frac_exact_covered")
    ax.set_ylabel("fractional_reward")
    ax.set_title(f"{dbin} tasks", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.85)


def plot_trajectories_grid(df: pd.DataFrame, out_path: Path, *, color_mode: str) -> None:
    """3 difficulty × 4 cell grid. Each panel contains only one cell, so the k
    set is consistent and the mean trajectory has no cross-cell zig-zag.
    """
    cells = list(CELL_LABELS.values())
    n_rows = 3
    n_cols = len(cells)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 11),
                             sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for r, dbin in enumerate(["hard", "mid", "easy"]):
        for c, cell in enumerate(cells):
            ax = axes[r, c]
            sg = df[(df["difficulty_bin"] == dbin) & (df["cell"] == cell)]
            if sg.empty:
                ax.text(0.5, 0.5, "(no data)", ha="center", va="center",
                        transform=ax.transAxes, color="gray")
                ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
                ax.grid(alpha=0.3)
                if r == 0: ax.set_title(cell, fontsize=10)
                if r == n_rows - 1: ax.set_xlabel("frac_exact_covered")
                if c == 0: ax.set_ylabel(f"{dbin}\nfractional_reward", fontsize=11)
                continue

            # Scatter underneath
            xs_all = sg["frac_exact_covered"].to_numpy() + rng.uniform(-0.005, 0.005, size=len(sg))
            ys_all = sg["fractional_reward"].to_numpy() + rng.uniform(-0.005, 0.005, size=len(sg))
            ax.scatter(xs_all, ys_all, color=CELL_COLORS[cell],
                       alpha=0.20, s=12, edgecolors="none", zorder=2)

            # Per-task polylines
            n_lines = 0; n_up = 0; n_down = 0
            for tid, sgg in sg.groupby("task_id"):
                if len(sgg) < 2:
                    continue
                sgg = sgg.sort_values("k")
                xs = sgg["frac_exact_covered"].to_numpy()
                ys = sgg["fractional_reward"].to_numpy()
                if color_mode == "cell":
                    line_color = CELL_COLORS[cell]
                else:
                    net = ys[-1] - ys[0]
                    if net > 0: line_color, n_up = "tab:green", n_up + 1
                    elif net < 0: line_color, n_down = "tab:red", n_down + 1
                    else: line_color = "gray"
                ax.plot(xs, ys, color=line_color, alpha=0.30, linewidth=0.7, zorder=3)
                n_lines += 1

            # Mean trajectory: now WITHIN one cell, so k set is consistent
            mt = sg.groupby("k").agg(
                x=("frac_exact_covered", "mean"),
                y=("fractional_reward", "mean"),
            ).reset_index().sort_values("k")
            ax.plot(mt["x"], mt["y"], color="black", linewidth=2.5,
                    marker="o", markersize=6, zorder=10)
            # annotate k values
            for _, row in mt.iterrows():
                ax.annotate(f"k={int(row['k'])}",
                            xy=(row["x"], row["y"]),
                            xytext=(4, 4), textcoords="offset points",
                            fontsize=7, color="black", zorder=11)

            ax.text(0.02, 0.98,
                    (f"n_tasks={n_lines}\n↑green={n_up}  ↓red={n_down}"
                     if color_mode == "signed" else f"n_tasks={n_lines}"),
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, color="black",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="lightgray", alpha=0.85))

            ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.3)
            if r == 0: ax.set_title(cell, fontsize=10)
            if r == n_rows - 1: ax.set_xlabel("frac_exact_covered")
            if c == 0: ax.set_ylabel(f"{dbin}\nfractional_reward", fontsize=11)

    if color_mode == "signed":
        handles = [
            plt.Line2D([0], [0], color="tab:green", lw=2, label="task improved (last y > first y)"),
            plt.Line2D([0], [0], color="tab:red", lw=2, label="task got worse"),
            plt.Line2D([0], [0], color="black", lw=2.5, marker="o",
                       label="within-cell mean trajectory across k"),
        ]
        fig.legend(handles=handles, loc="upper center", ncols=3,
                   bbox_to_anchor=(0.5, 1.02), fontsize=9)
        title = ("Per-task trajectories per (difficulty × cell). "
                 "Each panel uses only one cell, so k set is consistent.")
    else:
        title = ("Per-task trajectories per (difficulty × cell), line color = cell.")
    fig.suptitle(title, y=1.04, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_trajectories(df: pd.DataFrame, out_path: Path, *, color_mode: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=True)
    for ax, dbin in zip(axes, ["hard", "mid", "easy"]):
        sub = df[df["difficulty_bin"] == dbin]
        _plot_panel(ax, sub, color_mode=color_mode, dbin=dbin)
    if color_mode == "cell":
        # Add a cell-color legend at fig level
        handles = [
            plt.Line2D([0], [0], color=c, lw=2, label=label)
            for label, c in CELL_COLORS.items()
        ]
        fig.legend(handles=handles, loc="upper center", ncols=4,
                   bbox_to_anchor=(0.5, 1.04), fontsize=9)
        title = ("Per-task trajectories (line color = cell). "
                 "No binning of x; each line = one task's path across k conditions.")
    else:
        handles = [
            plt.Line2D([0], [0], color="tab:green", lw=2, label="task improved (last y > first y)"),
            plt.Line2D([0], [0], color="tab:red", lw=2, label="task got worse"),
            plt.Line2D([0], [0], color="black", lw=2.5, marker="o",
                       label="mean trajectory across all tasks"),
        ]
        fig.legend(handles=handles, loc="upper center", ncols=3,
                   bbox_to_anchor=(0.5, 1.04), fontsize=9)
        title = ("Per-task trajectories colored by net lift sign. "
                 "Green dominance ⇒ paired test direction is positive.")
    fig.suptitle(title, y=1.10, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=140)
    plt.close(fig)
    print(f"Wrote {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--search-root", type=Path, default=DEFAULT_SEARCH_ROOT)
    p.add_argument("--atoms-file", type=Path, default=DEFAULT_ATOMS)
    p.add_argument("--run-dirs", nargs="+", default=DEFAULT_RUN_DIRS)
    p.add_argument("--out-cell", type=Path,
                   default=ROOT / "analysis" / "saturation_per_task_trajectories.png")
    p.add_argument("--out-signed", type=Path,
                   default=ROOT / "analysis" / "saturation_per_task_trajectories_signed.png")
    p.add_argument("--out-grid-signed", type=Path,
                   default=ROOT / "analysis" / "saturation_per_task_trajectories_grid_signed.png")
    p.add_argument("--out-grid-cell", type=Path,
                   default=ROOT / "analysis" / "saturation_per_task_trajectories_grid_cell.png")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.atoms_file.exists():
        raise SystemExit(f"Missing {args.atoms_file}")
    atoms_map = json.loads(args.atoms_file.read_text(encoding="utf-8"))
    df = collect(args.search_root, atoms_map, args.run_dirs)
    if df.empty:
        print("No data.")
        return 1
    df = add_difficulty_bin(df)
    print(f"Loaded {len(df)} (task, condition) rows.")
    plot_trajectories(df, args.out_cell, color_mode="cell")
    plot_trajectories(df, args.out_signed, color_mode="signed")
    plot_trajectories_grid(df, args.out_grid_signed, color_mode="signed")
    plot_trajectories_grid(df, args.out_grid_cell, color_mode="cell")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
