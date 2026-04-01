"""Layer 2 — metric extraction helpers.

Pure functions that operate on the dicts / DataFrames produced by LogLoader.
No side-effects, no file I/O.
"""
from __future__ import annotations

from typing import Any

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]

from monitor.loader import episode_skill_stats


# =========================================================================
# Per-episode helpers (operate on a single episode dict)
# =========================================================================

def episode_summary(ep: dict) -> dict:
    """Flatten one episode dict into a compact summary dict."""
    ref = ep.get("reflection") or {}
    outcome = ref.get("outcome", {})
    gap = ref.get("capability_gap", {})
    rq = ref.get("reflection_quality", {})
    swdv = ref.get("swdv_attribution", {})
    sk = episode_skill_stats(ep)

    tool_calls = ep.get("num_tool_calls", 0)
    tool_errors = ep.get("tool_error_count", 0)

    return {
        "episode_id": ep.get("episode_id"),
        "duration_sec": ep.get("duration_sec"),
        "num_tool_calls": tool_calls,
        "tool_error_count": tool_errors,
        "tool_error_rate": tool_errors / tool_calls if tool_calls else 0.0,
        "max_turns_reached": ep.get("max_turns_reached", False),
        "skills_loaded": ep.get("skills_loaded", []),
        "skills_loaded_count": len(ep.get("skills_loaded", [])),
        "load_skill_counts_by_name": sk["load_skill_counts_by_name"],
        "skill_load_success_counts_by_name": sk["skill_load_success_counts_by_name"],
        "num_unique_skills_loaded": sk["num_unique_skills_loaded"],
        "total_load_skill_attempts": sk["total_load_skill_attempts"],
        "total_skill_load_successes": sk["total_skill_load_successes"],
        "outcome_success": outcome.get("success"),
        "outcome_score": outcome.get("score"),
        "outcome_source": outcome.get("source"),
        "swdv_statuses": {
            phase: (data.get("status") if isinstance(data, dict) else str(data))
            for phase, data in swdv.items()
        },
        "swdv_weakest": _weakest_phase(swdv),
        "gap_phase": gap.get("phase"),
        "gap_type": gap.get("gap_type"),
        "gap_description": gap.get("description", ""),
        "evidence_coverage": rq.get("evidence_coverage"),
        "attribution_stability": rq.get("attribution_stability"),
    }


# =========================================================================
# Cross-experiment aggregations (operate on list[dict] or DataFrame)
# =========================================================================

def success_rate_rolling(df: Any, window: int = 5) -> Any:
    """Rolling success rate over episodes. Returns a Series."""
    _require_pandas()
    return df["outcome_success"].astype(float).rolling(window, min_periods=1).mean()


def score_trajectory(df: Any) -> dict:
    """Mean and std of outcome_score across the experiment."""
    _require_pandas()
    scores = df["outcome_score"].dropna()
    return {
        "mean": float(scores.mean()) if len(scores) else None,
        "std": float(scores.std()) if len(scores) > 1 else None,
        "values": scores.tolist(),
    }


def evolve_acceptance(cycles: list[dict]) -> dict:
    """Count evolve cycle outcomes."""
    counts: dict[str, int] = {}
    for c in cycles:
        r = c.get("result", "unknown")
        counts[r] = counts.get(r, 0) + 1
    total = len(cycles)
    return {
        "total_cycles": total,
        "counts": counts,
        "acceptance_rate": counts.get("kept", 0) / total if total else None,
    }


def skill_timeline(snapshots: dict[str, dict]) -> list[dict]:
    """Return a list of ``{tag, skill_count, skill_names}`` ordered by tag.

    Useful for plotting skill inventory size over time.
    """
    timeline = []
    for tag in sorted(snapshots):
        inv = snapshots[tag]
        timeline.append({
            "tag": tag,
            "skill_count": len(inv),
            "skill_names": sorted(inv.keys()),
        })
    return timeline


def skill_diff(before: dict, after: dict) -> dict:
    """Compare two skill snapshots and return added/removed/kept sets."""
    before_names = set(before.keys())
    after_names = set(after.keys())
    return {
        "added": sorted(after_names - before_names),
        "removed": sorted(before_names - after_names),
        "kept": sorted(before_names & after_names),
    }


def swdv_weakness_matrix(episodes: list[dict]) -> list[dict]:
    """Build a per-episode SWDV status matrix for heatmap visualization.

    Returns list of ``{episode_id, sense, world_model, decide, value}``
    where values are numeric severity (0=strong .. 3=uncertain).
    """
    _STATUS_RANK = {"strong": 0, "partial": 1, "weak": 2, "uncertain": 3}
    rows = []
    for ep in episodes:
        ref = ep.get("reflection") or {}
        swdv = ref.get("swdv_attribution", {})
        row: dict[str, Any] = {"episode_id": ep.get("episode_id")}
        for phase in ("sense", "world_model", "decide", "value"):
            data = swdv.get(phase, {})
            status = data.get("status", "uncertain") if isinstance(data, dict) else "uncertain"
            row[phase] = _STATUS_RANK.get(status, 3)
        rows.append(row)
    return rows


def tool_usage_over_time(episodes: list[dict]) -> list[dict]:
    """Per-episode tool call and error counts."""
    return [
        {
            "episode_id": ep.get("episode_id"),
            "num_tool_calls": ep.get("num_tool_calls", 0),
            "tool_error_count": ep.get("tool_error_count", 0),
        }
        for ep in episodes
    ]


# =========================================================================
# Internal
# =========================================================================

_STATUS_ORDER = {"strong": 0, "partial": 1, "weak": 2, "uncertain": 3}


def _weakest_phase(swdv: dict) -> str | None:
    if not swdv:
        return None
    worst_phase: str | None = None
    worst_rank = -1
    for phase, data in swdv.items():
        if not isinstance(data, dict):
            continue
        rank = _STATUS_ORDER.get(data.get("status", "uncertain"), 3)
        if rank > worst_rank:
            worst_rank = rank
            worst_phase = phase
    return worst_phase


def _require_pandas() -> None:
    if pd is None:
        raise ImportError("pandas is required for this function")
