"""Evaluate every CorpDesk skill snapshot for one SWDV ablation."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from cwb.agentlab.agents.minimal_agent import DEFAULT_MODEL_KEY
from cwb.agentlab.run_corpdesk_ablation_evolve import ABLATIONS, resolve_ablation
from cwb.agentlab.agents.ovoskill_agent import _resolve_celluar_agent_root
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
        description="Run a CorpDesk task range once for every skills snapshot."
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--ablation", choices=ABLATIONS, required=True)
    parser.add_argument("--skill-files-root", required=True)
    parser.add_argument("--start-index", type=int, default=101)
    parser.add_argument("--end-index", type=int, default=132)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--avg-step-timeout", type=int, default=180)
    parser.add_argument("--max-tool-turns", type=int, default=10)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-initial", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--snapshot-stride",
        type=int,
        default=1,
        help=(
            "Evaluate only every Nth snapshot (default 1 = every snapshot). "
            "The initial and final snapshots are always kept, so validation-based "
            "selection and the final-vs-validation comparison stay possible. "
            "Use this to fit the sweep into a limited time budget: tasks within a "
            "snapshot run sequentially, so cost scales linearly with snapshot count."
        ),
    )
    parser.add_argument("--celluar-agent-root", default=None)
    parser.add_argument("--skip-complete", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    return parser.parse_args()


def discover_skill_snapshots(
    root: Path, include_initial: bool, snapshot_stride: int = 1
) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Skill files root does not exist: {root}")
    snapshots = [path for path in sorted(root.iterdir()) if path.is_dir()]
    if not include_initial:
        snapshots = [path for path in snapshots if "initial" not in path.name]
    snapshots = [path for path in snapshots if any(path.rglob("*.md"))]
    if not snapshots:
        raise ValueError(f"No skill snapshot directories with markdown skills found under {root}")
    if snapshot_stride > 1:
        last = len(snapshots) - 1
        snapshots = [
            path
            for index, path in enumerate(snapshots)
            if index % snapshot_stride == 0 or index == last or "initial" in path.name
        ]
    return snapshots


def run_snapshot(
    args: argparse.Namespace,
    snapshot_dir: Path,
    task_ids: list[str],
    cognitive_mode: str,
    enabled_organs: str,
) -> None:
    suffix_name = snapshot_dir.name.replace("/", "_").replace(" ", "_")
    snapshot_output = Path(args.exp_root).expanduser() / snapshot_dir.name
    complete_marker = snapshot_output / ".complete"
    failed_marker = snapshot_output / ".failed"
    if args.skip_complete and complete_marker.exists():
        LOGGER.info("Skipping completed snapshot %s", snapshot_dir.name)
        return
    snapshot_output.mkdir(parents=True, exist_ok=True)
    failed_marker.unlink(missing_ok=True)
    LOGGER.info("Starting test for skills snapshot %s", snapshot_dir)
    try:
        study = build_pack_study(
            server_url=args.server_url,
            task_ids=task_ids,
            agent_name="ovoskill",
            model_key=args.model_key,
            max_steps=args.max_steps,
            headless=args.headless,
            avg_step_timeout=args.avg_step_timeout,
            cognitive_mode=cognitive_mode,
            enabled_organs=enabled_organs,
            max_tool_turns=args.max_tool_turns,
            skills_dir=str(snapshot_dir),
            suffix=f"corpdesk_{args.ablation}_snapshot_{suffix_name}",
        )
        study.run(
            n_jobs=1,
            parallel_backend="sequential",
            strict_reproducibility=False,
            n_relaunch=1,
            exp_root=str(snapshot_output),
        )
        _, summary_df, _ = study.get_results(also_save=True)
    except Exception as exc:
        failed_marker.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        raise
    complete_marker.write_text("ok\n", encoding="utf-8")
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

    root = _resolve_celluar_agent_root(args.celluar_agent_root)
    cognitive_mode, enabled_organs_tuple, cognitive_config = resolve_ablation(
        args.ablation,
        root,
    )
    enabled_organs = ",".join(enabled_organs_tuple)

    task_ids = select_pack_task_ids("corpdesk_v1_", env="corpdesk")
    test_ids = slice_task_ids(task_ids, args.start_index, args.end_index)
    snapshots = discover_skill_snapshots(
        Path(args.skill_files_root).expanduser(),
        args.include_initial,
        args.snapshot_stride,
    )

    output_root = Path(args.exp_root).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "ablation": args.ablation,
                "cognitive_config": cognitive_config.to_dict(),
                "model_key": args.model_key,
                "task_ids": test_ids,
                "snapshots": [path.name for path in snapshots],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    LOGGER.info("CorpDesk test task count: %d", len(test_ids))
    LOGGER.info("Skill snapshots: %s", ", ".join(str(path) for path in snapshots))
    for snapshot_dir in snapshots:
        run_snapshot(
            args,
            snapshot_dir,
            test_ids,
            cognitive_mode,
            enabled_organs,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
