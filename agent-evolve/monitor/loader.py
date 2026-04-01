"""Layer 2 — LogLoader: read experiment data written by ExperimentRecorder.

Provides structured access to episodes, evolve cycles, skill snapshots,
and a convenience ``to_dataframe()`` for tabular analysis.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _episode_skill_stats(ep: dict) -> dict[str, Any]:
    """Fill skill count fields; supports logs written before those fields existed."""
    from collections import Counter

    if ep.get("skill_load_success_counts_by_name") is not None:
        attempt = ep.get("load_skill_counts_by_name") or {}
        success = ep["skill_load_success_counts_by_name"]
        return {
            "load_skill_counts_by_name": attempt,
            "skill_load_success_counts_by_name": success,
            "num_unique_skills_loaded": ep.get("num_unique_skills_loaded", len(success)),
            "total_load_skill_attempts": ep.get(
                "total_load_skill_attempts", sum(attempt.values()) if attempt else sum(success.values())
            ),
            "total_skill_load_successes": ep.get("total_skill_load_successes", sum(success.values())),
        }

    skills_seq = ep.get("skills_loaded", [])
    tool_calls = ep.get("tool_calls_log", [])
    success = dict(sorted(Counter(str(x).strip() for x in skills_seq if str(x).strip()).items()))
    attempt: Counter[str] = Counter()
    for t in tool_calls:
        if t.get("tool") != "load_skill":
            continue
        args = t.get("args") or {}
        name = args.get("name") if isinstance(args, dict) else None
        key = str(name).strip() if name else ""
        attempt[key or "(unknown)"] += 1
    attempt_dict = dict(sorted(attempt.items()))
    if not attempt_dict and success:
        # Legacy logs without tool_calls_log: cannot see failed retries; mirror successes.
        attempt_dict = dict(success)
    return {
        "load_skill_counts_by_name": attempt_dict,
        "skill_load_success_counts_by_name": success,
        "num_unique_skills_loaded": len(success),
        "total_load_skill_attempts": sum(attempt_dict.values()),
        "total_skill_load_successes": len(skills_seq),
    }


def episode_skill_stats(ep: dict) -> dict[str, Any]:
    """Per-episode skill load counts (works on new and legacy episode JSON)."""
    return _episode_skill_stats(ep)


class LogLoader:
    """Read-only view over one experiment's ``raw_logs/<name>/`` directory.

    Parameters
    ----------
    experiment_dir : Path
        Path to the experiment directory (e.g. ``monitor/raw_logs/my_exp``).
    """

    def __init__(self, experiment_dir: str | Path):
        self.dir = Path(experiment_dir)
        if not self.dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {self.dir}")

    # ------------------------------------------------------------------
    # Meta
    # ------------------------------------------------------------------

    @property
    def meta(self) -> dict:
        return _load_json(self.dir / "meta.json")

    # ------------------------------------------------------------------
    # Episodes
    # ------------------------------------------------------------------

    def episodes(self) -> list[dict]:
        """Return episode dicts sorted by episode_id."""
        ep_dir = self.dir / "episodes"
        if not ep_dir.is_dir():
            return []
        files = sorted(ep_dir.glob("episode_*.json"))
        return [_load_json(f) for f in files]

    def episode(self, episode_id: int) -> dict:
        """Load a single episode by id."""
        path = self.dir / "episodes" / f"episode_{episode_id:03d}.json"
        return _load_json(path)

    # ------------------------------------------------------------------
    # Evolve cycles
    # ------------------------------------------------------------------

    def evolve_cycles(self) -> list[dict]:
        """Return evolve cycle dicts sorted by cycle_id."""
        cyc_dir = self.dir / "evolve_cycles"
        if not cyc_dir.is_dir():
            return []
        files = sorted(cyc_dir.glob("cycle_*.json"))
        return [_load_json(f) for f in files]

    # ------------------------------------------------------------------
    # Skill snapshots
    # ------------------------------------------------------------------

    def skill_snapshots(self) -> dict[str, dict]:
        """Return ``{tag: inventory_dict}`` for all snapshots."""
        snap_dir = self.dir / "skill_snapshots"
        if not snap_dir.is_dir():
            return {}
        out: dict[str, dict] = {}
        for f in sorted(snap_dir.glob("*.json")):
            out[f.stem] = _load_json(f)
        return out

    # ------------------------------------------------------------------
    # Tabular conversion
    # ------------------------------------------------------------------

    def to_dataframe(self) -> Any:
        """One row per episode with flattened scalar metrics.

        Requires ``pandas``.  Returns a ``pd.DataFrame``.
        """
        if pd is None:
            raise ImportError("pandas is required for to_dataframe()")

        rows: list[dict] = []
        for ep in self.episodes():
            ref = ep.get("reflection") or {}
            outcome = ref.get("outcome", {})
            gap = ref.get("capability_gap", {})
            rq = ref.get("reflection_quality", {})

            swdv = ref.get("swdv_attribution", {})
            weakest = _weakest_phase(swdv)
            sk = episode_skill_stats(ep)

            rows.append({
                "episode_id": ep.get("episode_id"),
                "task": ep.get("task", ""),
                "duration_sec": ep.get("duration_sec"),
                "num_tool_calls": ep.get("num_tool_calls", 0),
                "tool_error_count": ep.get("tool_error_count", 0),
                "max_turns_reached": ep.get("max_turns_reached", False),
                "skills_loaded_count": len(ep.get("skills_loaded", [])),
                "skills_loaded": ep.get("skills_loaded", []),
                "load_skill_counts_by_name": sk["load_skill_counts_by_name"],
                "skill_load_success_counts_by_name": sk["skill_load_success_counts_by_name"],
                "num_unique_skills_loaded": sk["num_unique_skills_loaded"],
                "total_load_skill_attempts": sk["total_load_skill_attempts"],
                "total_skill_load_successes": sk["total_skill_load_successes"],
                "outcome_success": outcome.get("success"),
                "outcome_score": outcome.get("score"),
                "outcome_source": outcome.get("source"),
                "swdv_weakest": weakest,
                "gap_phase": gap.get("phase"),
                "gap_type": gap.get("gap_type"),
                "evidence_coverage": rq.get("evidence_coverage"),
                "attribution_stability": rq.get("attribution_stability"),
            })

        return pd.DataFrame(rows)


_STATUS_ORDER = {"strong": 0, "partial": 1, "weak": 2, "uncertain": 3}


def _weakest_phase(swdv: dict) -> str | None:
    """Return the phase name with the worst status."""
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
