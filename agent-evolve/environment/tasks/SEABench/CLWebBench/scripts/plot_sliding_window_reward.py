"""Plot sliding-window reward curves from one sweep_curves.csv file.

By default, this script searches `.agentlab_results/` and uses the newest
`sweep_curves.csv`. Curves are grouped by `history_label` within that file.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT.parent / ".agentlab_results"
DEFAULT_OUTPUT_DIR = ROOT / "plots" / "csv_results"
DEFAULT_OUTPUT_PREFIX = "sliding_window_reward"
MPL_CONFIG_DIR = ROOT / ".mplconfig"

os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class CurveData:
    label: str
    csv_path: Path
    orders: list[int]
    window_rewards: list[float]


def _reward_view_transform(value: float, reward_view: str) -> float:
    if reward_view == "fractional":
        return value
    if reward_view == "binary":
        # Treat all partial rewards as failures in binary view.
        return 1.0 if value >= 1.0 else 0.0
    raise ValueError(f"Unsupported reward view: {reward_view!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot sliding-window reward curves from one sweep_curves.csv file."
    )
    parser.add_argument(
        "curves_csv",
        nargs="?",
        help=(
            "Optional explicit path to one sweep_curves.csv (or a sweep directory). "
            "If omitted, the script picks the newest one under --search-root."
        ),
    )
    parser.add_argument(
        "--sweep-dir",
        default="",
        help="Optional sweep directory path that contains sweep_curves.csv.",
    )
    parser.add_argument(
        "--search-root",
        default=str(DEFAULT_RESULTS_ROOT),
        help="Root directory to search when CSV paths are not provided.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=10,
        help="Sliding window size for reward averaging.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Optional output image path. "
            "If omitted, auto-generates under --output-dir using the sweep folder name."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for auto-generated output file names.",
    )
    parser.add_argument(
        "--output-prefix",
        default=DEFAULT_OUTPUT_PREFIX,
        help="Prefix for auto-generated output file names.",
    )
    parser.add_argument(
        "--title",
        default="Sliding Window Reward",
        help="Figure title.",
    )
    parser.add_argument(
        "--reward-view",
        choices=("fractional", "binary"),
        default="binary",
        help=(
            "How to interpret raw reward values from sweep_curves.csv. "
            "binary maps rewards < 1.0 to 0 and >= 1.0 to 1."
        ),
    )
    return parser.parse_args()


def _moving_average(values: list[float], window_size: int) -> list[float]:
    if window_size <= 0:
        raise ValueError("--window must be positive.")
    output: list[float] = []
    for index in range(len(values)):
        start = max(0, index - window_size + 1)
        window = values[start : index + 1]
        output.append(sum(window) / len(window))
    return output


def discover_curves_csv(search_root: Path) -> Path:
    if not search_root.exists():
        raise FileNotFoundError(f"Search root does not exist: {search_root}")
    candidates = list(search_root.rglob("sweep_curves.csv"))
    if not candidates:
        raise FileNotFoundError(f"No sweep_curves.csv found under {search_root}")

    pattern = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")

    def _candidate_key(path: Path) -> tuple[datetime, float]:
        best_dt = datetime.min
        for part in path.parts:
            match = pattern.search(part)
            if not match:
                continue
            try:
                dt = datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S")
            except ValueError:
                continue
            if dt > best_dt:
                best_dt = dt
        return (best_dt, path.stat().st_mtime)

    candidates.sort(key=_candidate_key, reverse=True)
    return candidates[0]


def resolve_curves_csv(args: argparse.Namespace) -> Path:
    if args.sweep_dir:
        sweep_dir = Path(args.sweep_dir).expanduser().resolve()
        candidate = sweep_dir / "sweep_curves.csv"
        if not candidate.exists():
            raise FileNotFoundError(f"Missing sweep_curves.csv in sweep dir: {sweep_dir}")
        return candidate

    if args.curves_csv:
        candidate = Path(args.curves_csv).expanduser().resolve()
        if candidate.is_dir():
            candidate = candidate / "sweep_curves.csv"
        if not candidate.exists():
            raise FileNotFoundError(f"sweep_curves.csv not found: {candidate}")
        return candidate

    return discover_curves_csv(Path(args.search_root).expanduser().resolve())


def _sanitize_filename_part(name: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-")
    return sanitized or "sweep"


def resolve_output_path(args: argparse.Namespace, curves_csv: Path) -> Path:
    if args.output:
        return Path(args.output).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    sweep_name = _sanitize_filename_part(curves_csv.parent.name)
    filename = f"{args.output_prefix}_{sweep_name}_{args.reward_view}.png"
    return output_dir / filename


def load_curves_from_sweep(csv_path: Path, window_size: int, reward_view: str) -> list[CurveData]:
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")
    required = {"history_label", "order", "reward"}
    if not required.issubset(rows[0].keys()):
        raise ValueError(
            f"CSV missing required columns {sorted(required)}: {csv_path}"
        )

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        label = (row.get("history_label") or "").strip() or "Unknown"
        grouped.setdefault(label, []).append(row)

    preferred_order = ["ISO", "K=10", "Full"]
    labels = sorted(
        grouped.keys(),
        key=lambda x: (preferred_order.index(x) if x in preferred_order else len(preferred_order), x),
    )

    curves: list[CurveData] = []
    for label in labels:
        group_rows = grouped[label]
        group_rows.sort(key=lambda row: int(row.get("order", "0")))
        orders = [int(row.get("order", idx + 1)) for idx, row in enumerate(group_rows)]
        rewards = [
            _reward_view_transform(float(row["reward"]), reward_view=reward_view)
            for row in group_rows
        ]
        curves.append(
            CurveData(
                label=label,
                csv_path=csv_path,
                orders=orders,
                window_rewards=_moving_average(rewards, window_size),
            )
        )
    return curves

def plot_curves(
    curves: list[CurveData],
    output_path: Path,
    title: str,
    window_size: int,
    reward_view: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    styles = [
        {"color": "tab:orange", "linestyle": "-"},
        {"color": "tab:blue", "linestyle": "-"},
        {"color": "tab:red", "linestyle": "--"},
    ]
    
    plt.figure(figsize=(10, 6))
    for curve, style in zip(curves, styles):
        plt.plot(
            curve.orders,
            curve.window_rewards,
            linewidth=2.2,
            color=style["color"],
            linestyle=style["linestyle"],
            label=curve.label,
        )

    plt.ylim(-0.02, 1.02)
    plt.xlim(1, max(max(curve.orders) for curve in curves))
    plt.xlabel("Task Order")
    plt.ylabel(f"Sliding Window Reward (w={window_size}, {reward_view})")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> int:
    args = parse_args()
    curves_csv = resolve_curves_csv(args)

    curves = load_curves_from_sweep(curves_csv, args.window, args.reward_view)
    if not curves:
        raise ValueError(f"No curves found in {curves_csv}")
    output_path = resolve_output_path(args, curves_csv)
    plot_title = f"{args.title} ({args.reward_view})"
    plot_curves(curves, output_path, plot_title, args.window, args.reward_view)

    print(f"Source sweep_curves.csv: {curves_csv}")
    print(f"Reward view: {args.reward_view}")
    print("Plotted labels:")
    for curve in curves:
        print(f"- {curve.label}")
    print(f"Saved figure to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
