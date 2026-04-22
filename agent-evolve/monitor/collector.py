"""Layer 1 — ExperimentRecorder: passive, file-based data collection.

Records episode traces, evolve cycle results, and skill snapshots to a
structured directory under ``monitor/raw_logs/<experiment_name>/``.
This module never imports from ``agent`` or ``evolve`` — it only receives
plain dicts and writes JSON files.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
from typing import Any


def _json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _skill_load_success_counts(skills_loaded: list) -> dict[str, int]:
    """Count successful ``load_skill`` results (order in trace.skills_loaded)."""
    names = [str(x).strip() for x in skills_loaded if str(x).strip()]
    return dict(sorted(Counter(names).items()))


def _load_skill_attempt_counts(tool_calls_log: list) -> dict[str, int]:
    """Count every ``load_skill`` tool invocation from the trace (incl. failures)."""
    c: Counter[str] = Counter()
    for t in tool_calls_log:
        if t.get("tool") != "load_skill":
            continue
        args = t.get("args") or {}
        name = args.get("name") if isinstance(args, dict) else None
        key = str(name).strip() if name else ""
        c[key or "(unknown)"] += 1
    return dict(sorted(c.items()))


class ExperimentRecorder:
    """Writes structured JSON files for one experiment run.

    Parameters
    ----------
    experiment_name : str
        Human-readable label (also used as the directory name).
    base_dir : Path
        Parent of ``<experiment_name>/`` (typically ``monitor/raw_logs``).
    config : dict
        Experiment hyper-params to persist in ``meta.json``.
    save_messages : bool
        If True, episode files include the full message history.
    """

    def __init__(
        self,
        experiment_name: str,
        base_dir: Path,
        config: dict,
        save_messages: bool = False,
        initial_cycle_id: int = 0,
        resume: bool = False,
        resume_info: dict | None = None,
    ):
        self.name = experiment_name
        self.run_dir = base_dir / experiment_name
        self.save_messages = save_messages
        # ``initial_cycle_id`` lets the caller seed the counter past cycles
        # recorded in a prior run — keeps the recorder a passive sink and
        # keeps recovery state the caller's concern.
        self._cycle_counter = initial_cycle_id

        self.run_dir.mkdir(parents=True, exist_ok=True)

        meta_path = self.run_dir / "meta.json"
        if resume and meta_path.exists():
            # Preserve the original run's start_time/git_hash/config, but
            # record this restart (new config, new git_hash) under
            # ``resume_events`` so invocation history is recoverable.
            self._meta = json.loads(meta_path.read_text())
            event = {
                "at": _now_iso(),
                "git_hash": _git_hash(),
                "config": config,
                "model": os.getenv("MODEL_ID", "gpt-4o"),
            }
            if resume_info:
                event.update(resume_info)
            self._meta.setdefault("resume_events", []).append(event)
            _json_dump(self._meta, meta_path)
        else:
            # Fresh run: write new meta.
            self._meta = {
                "experiment_name": experiment_name,
                "config": config,
                "model": os.getenv("MODEL_ID", "gpt-4o"),
                "git_hash": _git_hash(),
                "start_time": _now_iso(),
                "end_time": None,
            }
            _json_dump(self._meta, meta_path)

    # ------------------------------------------------------------------
    # Episode recording
    # ------------------------------------------------------------------

    def record_episode(
        self,
        episode_id: int,
        trace_dict: dict,
        reflection: dict | None,
        duration_sec: float,
    ) -> Path:
        """Persist one episode's data and return the written path."""
        tool_calls = trace_dict.get("tool_calls_log", [])
        tool_error_count = sum(
            1 for t in tool_calls
            if str(t.get("result_preview", "")).startswith("Error:")
        )
        final = trace_dict.get("final_response", "")
        skills_seq = trace_dict.get("skills_loaded", [])
        success_counts = _skill_load_success_counts(skills_seq)
        attempt_counts = _load_skill_attempt_counts(tool_calls)

        record: dict[str, Any] = {
            "episode_id": episode_id,
            "task": trace_dict.get("task", ""),
            "timestamp": _now_iso(),
            "duration_sec": round(duration_sec, 3),
            "num_tool_calls": len(tool_calls),
            "tool_error_count": tool_error_count,
            "max_turns_reached": final.strip() == "(max turns reached)",
            "skills_loaded": skills_seq,
            # Per-skill counts: attempts = every load_skill call; successes = trace list only
            "load_skill_counts_by_name": attempt_counts,
            "skill_load_success_counts_by_name": success_counts,
            "num_unique_skills_loaded": len(success_counts),
            "total_load_skill_attempts": sum(attempt_counts.values()),
            "total_skill_load_successes": len(skills_seq),
            "final_response": final[:2000],
            "reflection": reflection,
        }

        if self.save_messages:
            record["messages"] = trace_dict.get("messages", [])

        out = self.run_dir / "episodes" / f"episode_{episode_id:03d}.json"
        _json_dump(record, out)
        return out

    # ------------------------------------------------------------------
    # Evolve cycle recording
    # ------------------------------------------------------------------

    def record_evolve_cycle(
        self,
        after_episode: int,
        result: dict,
        duration_sec: float,
    ) -> Path:
        self._cycle_counter += 1
        record = {
            "cycle_id": self._cycle_counter,
            "after_episode": after_episode,
            "timestamp": _now_iso(),
            "duration_sec": round(duration_sec, 3),
            "proposal": result.get("proposal"),
            "result": result.get("result"),
        }
        out = self.run_dir / "evolve_cycles" / f"cycle_{self._cycle_counter:03d}.json"
        _json_dump(record, out)
        return out

    # ------------------------------------------------------------------
    # Skill snapshots
    # ------------------------------------------------------------------

    def snapshot_skills(self, tag: str, skills: dict[str, dict], seq: int = 0) -> Path:
        """Save a point-in-time inventory of the skill library.

        ``skills`` should be ``skill_loader.skills`` — a dict mapping
        skill name to its metadata dict.  ``seq`` is a sort-key prefix
        so snapshots stay in chronological order.
        """
        inventory = {}
        for name, s in skills.items():
            inventory[name] = {
                "layer": s.get("layer"),
                "phase": s.get("meta", {}).get("phase"),
                "description": s.get("meta", {}).get("description", ""),
            }
        filename = f"{seq:04d}_{tag}.json"
        out = self.run_dir / "skill_snapshots" / filename
        _json_dump(inventory, out)
        return out

    def snapshot_skill_files(self, source_skills_dir: Path, tag: str, seq: int = 0) -> Path:
        """Copy the entire skills directory tree (all files, e.g. every ``SKILL.md``).

        Stored under ``skill_files/<seq>_<tag>/`` mirroring the source layout.
        """
        dest = self.run_dir / "skill_files" / f"{seq:04d}_{tag}"
        source_skills_dir = source_skills_dir.resolve()

        if not source_skills_dir.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.mkdir(parents=True, exist_ok=True)
            marker = dest / "_SOURCE_MISSING.txt"
            marker.write_text(
                f"skills_dir did not exist at snapshot time:\n{source_skills_dir}\n",
                encoding="utf-8",
            )
            return dest

        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(source_skills_dir, dest)
        return dest

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------

    def finalize(self) -> None:
        """Write end timestamp to meta.json."""
        self._meta["end_time"] = _now_iso()
        _json_dump(self._meta, self.run_dir / "meta.json")
