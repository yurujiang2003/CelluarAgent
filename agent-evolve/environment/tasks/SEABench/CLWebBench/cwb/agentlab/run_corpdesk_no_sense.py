"""Run CorpDesk Sense-ablation train/test packs for one model."""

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
    parser = argparse.ArgumentParser(description="Run CorpDesk no-Sense train/test packs.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--avg-step-timeout", type=int, default=180)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--skills-dir",
        default=None,
        help="Load OvOSkills from this directory instead of CelluarAgent's default skills directory.",
    )
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    return parser.parse_args()


def run_split(args: argparse.Namespace, split_name: str, task_ids: list[str]) -> None:
    LOGGER.info(
        "Starting %s for %s: %s..%s (%d tasks)",
        split_name,
        args.model_key,
        task_ids[0],
        task_ids[-1],
        len(task_ids),
    )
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
        skills_dir=args.skills_dir,
        suffix=f"corpdesk_no_sense_{split_name}",
    )
    study.run(
        n_jobs=1,
        parallel_backend="sequential",
        strict_reproducibility=False,
        n_relaunch=1,
        exp_root=args.exp_root,
    )
    _, summary_df, _ = study.get_results(also_save=True)
    print(f"{split_name} task order: {task_ids}")
    print(f"{split_name} study directory: {study.dir}")
    print(summary_df.to_string())


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    _require_openrouter_if_needed(args.model_key)
    _check_server(args.server_url)
    patch_agentlab_error_report()
    os.environ.setdefault("AGENTLAB_EXP_ROOT", args.exp_root)

    task_ids = select_pack_task_ids("corpdesk_v1_", env="corpdesk")
    train_ids = slice_task_ids(task_ids, 1, 100)
    test_ids = slice_task_ids(task_ids, 101, len(task_ids))

    LOGGER.info("CorpDesk task count: %d", len(task_ids))
    run_split(args, "train", train_ids)
    run_split(args, "test", test_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
