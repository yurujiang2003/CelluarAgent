"""Build a fixed corpus of (task_id → trajectory + atoms) for the
atom-overlap intervention experiment.

Walks the specified ISO baseline run dirs and for each task extracts the
full ``history_record`` (instruction + steps) plus that task's atom set
from ``analysis/task_atoms.json``. The corpus is later loaded by
``InjectedOverlapMemory`` to inject controlled history into intervention
runs.

Why use ISO trajectories rather than k-history trajectories?
    ISO trajectories are produced without any in-context history, so they
    are NOT contaminated by prior-task signal — they reflect what the
    agent does on each task in isolation. This makes them the cleanest
    "ground-truth single-task example" we can inject.

Output format:
    {
      "<task_id>": {
        "env": "shopping" | "corpdesk",
        "instruction": "<full instruction with env preamble>",
        "instruction_stripped": "<env preamble removed>",
        "atoms": [["kind", "key", "flavor"], ...],
        "reward": 0.83,
        "matched_points": 5,
        "total_points": 6,
        "steps": [
          {"step": 1, "url": "...", "title": "...",
           "history_axtree_txt": "...", "reasoning": "...",
           "action": "...", "last_action": "", "last_action_error": ""},
          ...
        ],
        "source_run": "<run dir name>"
      },
      ...
    }
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


_ENV_PREAMBLE_MARKER = "\n\nTask: "


def _strip_env_boilerplate(instruction: str) -> str:
    """Same logic as ``cwb/agentlab/agents/memory/rag.py:_strip_env_boilerplate``.

    Duplicated here so this script has no runtime dependency on cwb.
    """
    if not instruction:
        return ""
    idx = instruction.find(_ENV_PREAMBLE_MARKER)
    if idx >= 0:
        return instruction[idx + len(_ENV_PREAMBLE_MARKER):].strip()
    return instruction.strip()


def _walk_iso_runs(run_dirs: list[Path]) -> list[Path]:
    """Find every ISO sub-cell under each provided run dir.

    Sweeps store one cell per sub-directory (e.g. ``01_..._iso``) with a
    ``summary.json``. We accept any cell whose summary reports
    ``history_policy=="iso"``, regardless of the dir name.
    """
    cells = []
    for parent in run_dirs:
        if not parent.is_dir():
            print(f"  skip (missing): {parent}")
            continue
        for cond in sorted(parent.iterdir()):
            sf = cond / "summary.json"
            if not sf.exists():
                continue
            try:
                summary = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (summary.get("history_policy") or "") == "iso":
                cells.append(cond)
    return cells


def _extract_one_cell(cell_dir: Path, atoms_map: dict, out: dict) -> int:
    """Add tasks from a single ISO cell to `out`. Returns count added."""
    n_added = 0
    for sub in sorted(cell_dir.iterdir()):
        trf = sub / "task_result.json"
        if not trf.exists():
            continue
        try:
            result = json.loads(trf.read_text(encoding="utf-8"))
        except Exception:
            continue
        tid = result.get("task_id") or sub.name.split("_", 1)[-1]
        if tid not in atoms_map:
            # Atom extraction skipped this task or task_atoms.json is stale.
            continue
        history_record = result.get("history_record") or {}
        steps_raw = history_record.get("steps") or []
        if not steps_raw:
            continue   # No usable trajectory; skip.

        # If we've already seen this task_id from another ISO run, prefer the
        # one with higher reward (more informative trajectory). Ties break
        # towards the first-seen entry.
        existing = out.get(tid)
        new_reward = float(result.get("reward") or 0.0)
        if existing is not None and float(existing.get("reward") or 0.0) >= new_reward:
            continue

        instruction = history_record.get("instruction") or ""
        atoms = atoms_map[tid].get("atoms") or []
        env = atoms_map[tid].get("env") or ""

        out[tid] = {
            "env": env,
            "instruction": instruction,
            "instruction_stripped": _strip_env_boilerplate(instruction),
            "atoms": atoms,
            "reward": new_reward,
            "matched_points": int(result.get("matched_points") or 0),
            "total_points": int(result.get("total_points") or 0),
            "steps": [
                {
                    "step": int(s.get("step") or (i + 1)),
                    "url": s.get("url") or "",
                    "title": s.get("title") or "",
                    "history_axtree_txt": s.get("history_axtree_txt") or "",
                    "reasoning": s.get("reasoning") or "",
                    "action": s.get("action") or "",
                    "last_action": s.get("last_action") or "",
                    "last_action_error": s.get("last_action_error") or "",
                }
                for i, s in enumerate(steps_raw)
            ],
            "source_run": cell_dir.parent.name,
        }
        n_added += 1
    return n_added


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--search-root",
        type=Path,
        default=ROOT.parent / ".agentlab_results",
        help="Parent dir holding the sweep directories.",
    )
    ap.add_argument(
        "--run-dirs",
        nargs="+",
        default=[
            "2026-04-30_00-32-38_corpdesk-iccl-sweep-1-66",
            "2026-04-26_20-10-28_shop-iccl-sweep-1-137",
            "2026-04-25_20-17-24_shop-iccl-sweep-1-137",
        ],
        help="Run-dir names to scan for ISO cells.",
    )
    ap.add_argument(
        "--atoms-file",
        type=Path,
        default=ROOT / "analysis" / "task_atoms.json",
    )
    ap.add_argument(
        "--out-corpus",
        type=Path,
        default=ROOT / "analysis" / "intervention_corpus.json",
    )
    args = ap.parse_args()

    atoms_map = json.loads(args.atoms_file.read_text(encoding="utf-8"))
    cells = _walk_iso_runs([args.search_root / d for d in args.run_dirs])
    print(f"Found {len(cells)} ISO cell(s):")
    for c in cells:
        print(f"  - {c.parent.name}/{c.name}")

    corpus: dict = {}
    total_added = 0
    for cell in cells:
        n = _extract_one_cell(cell, atoms_map, corpus)
        total_added += n
        print(f"  {cell.parent.name}/{cell.name}: +{n} tasks")

    args.out_corpus.parent.mkdir(parents=True, exist_ok=True)
    args.out_corpus.write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    by_env: dict[str, int] = {}
    for v in corpus.values():
        by_env[v.get("env") or "?"] = by_env.get(v.get("env") or "?", 0) + 1
    print(f"\nCorpus written: {args.out_corpus}")
    print(f"  total unique task_ids: {len(corpus)}  (added {total_added} considering duplicates)")
    for env, n in sorted(by_env.items()):
        print(f"  {env}: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
