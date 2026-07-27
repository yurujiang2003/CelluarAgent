"""Evaluate CorpDesk no-Sense test tasks for each evolved skill snapshot."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from cwb.agentlab.agents.minimal_agent import DEFAULT_MODEL_KEY
from cwb.agentlab.run_smoke import _check_server, _require_openrouter_if_needed
from cwb.agentlab.run_task_pack import (
    build_pack_study,
    patch_agentlab_error_report,
    select_pack_task_ids,
    slice_task_ids,
)


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CorpDesk no-Sense test tasks once for each skills snapshot."
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--skill-files-root", required=True)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--avg-step-timeout", type=int, default=180)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-initial", action="store_true")
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    return parser.parse_args()


def discover_skill_snapshots(root: Path, include_initial: bool) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Skill files root does not exist: {root}")
    snapshots = [path for path in sorted(root.iterdir()) if path.is_dir()]
    if not include_initial:
        snapshots = [path for path in snapshots if "initial" not in path.name]
    snapshots = [path for path in snapshots if any(path.rglob("*.md"))]
    if not snapshots:
        raise ValueError(f"No skill snapshot directories with markdown skills found under {root}")
    return snapshots


def run_snapshot(args: argparse.Namespace, snapshot_dir: Path, task_ids: list[str]) -> None:
    suffix_name = snapshot_dir.name.replace("/", "_").replace(" ", "_")
    LOGGER.info("Starting test for skills snapshot %s", snapshot_dir)
    study = build_pack_study(
        server_url=args.server_url,
        task_ids=task_ids,
        agent_name="ovoskill",
        model_key=args.model_key,
        max_steps=args.max_steps,
        headless=args.headless,
        avg_step_timeout=args.avg_step_timeout,
        cognitive_mode="swdv_partial",
        enabled_organs="world_model,decide,value",
        skills_dir=str(snapshot_dir),
        suffix=f"corpdesk_no_sense_test_skills_{suffix_name}",
    )
    study.run(
        n_jobs=1,
        parallel_backend="sequential",
        strict_reproducibility=False,
        n_relaunch=1,
        exp_root=args.exp_root,
    )
    _, summary_df, _ = study.get_results(also_save=True)
    print(f"skills snapshot: {snapshot_dir}")
    print(f"test task order: {task_ids}")
    print(f"study directory: {study.dir}")
    print(summary_df.to_string())


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    _require_openrouter_if_needed(args.model_key)
    _check_server(args.server_url)
    patch_agentlab_error_report()
    os.environ.setdefault("AGENTLAB_EXP_ROOT", args.exp_root)

    task_ids = select_pack_task_ids("corpdesk_v1_", env="corpdesk")
    test_ids = slice_task_ids(task_ids, 101, len(task_ids))
    snapshots = discover_skill_snapshots(Path(args.skill_files_root).expanduser(), args.include_initial)

    LOGGER.info("CorpDesk test task count: %d", len(test_ids))
    LOGGER.info("Skill snapshots: %s", ", ".join(str(path) for path in snapshots))
    for snapshot_dir in snapshots:
        run_snapshot(args, snapshot_dir, test_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
