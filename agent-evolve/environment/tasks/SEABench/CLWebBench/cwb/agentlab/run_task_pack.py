"""CLI entry point for running a CWB task pack through AgentLab."""

from __future__ import annotations

import argparse
import logging
import os
import random
from pathlib import Path

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.agents.minimal_agent import (
    DEFAULT_MODEL_KEY,
    TEST_MODEL_KEY,
    CWBMinimalGroundedAgentArgs,
    CWBRawBidSmokeAgentArgs,
)
from cwb.agentlab.agents.rag_agent import CWBRAGAgentArgs
from cwb.agentlab.benchmark import make_cwb_benchmark
from cwb.agentlab.run_smoke import _check_server, _require_openrouter_if_needed
from cwb.tasks.registry import TaskRegistry

ensure_agentlab_available()


LOGGER = logging.getLogger(__name__)


def select_pack_task_ids(pack_prefix: str, env: str = "shopping") -> list[str]:
    """Return task ids that belong to one task pack prefix within one environment."""

    registry = TaskRegistry()
    task_ids = sorted(
        task.task_id
        for task in registry.list_by_env(env)
        if task.task_id.startswith(pack_prefix)
    )
    if not task_ids:
        raise ValueError(f"No {env} tasks found for pack prefix {pack_prefix!r}.")
    return task_ids


def shuffled_task_ids(task_ids: list[str], shuffle_seed: int | None) -> list[str]:
    """Shuffle task ids reproducibly when a seed is provided."""

    ordered = list(task_ids)
    if shuffle_seed is None:
        return ordered
    rng = random.Random(shuffle_seed)
    rng.shuffle(ordered)
    return ordered


def build_pack_study(
    server_url: str,
    task_ids: list[str],
    agent_name: str,
    model_key: str,
    max_steps: int,
    headless: bool,
):
    from agentlab.experiments.study import make_study

    benchmark = make_cwb_benchmark(
        server_url=server_url,
        task_ids=[f"cwb.{task_id}" for task_id in task_ids],
        max_steps=max_steps,
        headless=headless,
        task_seed=0,
    )
    benchmark.name = "cwb_task_pack"

    if agent_name == "raw_bid":
        agent_args = CWBRawBidSmokeAgentArgs(model_key=model_key)
    elif agent_name == "grounded":
        agent_args = CWBMinimalGroundedAgentArgs(model_key=model_key)
    elif agent_name == "rag":
        agent_args = CWBRAGAgentArgs(model_key=model_key)
    else:
        raise ValueError(f"Unknown agent={agent_name!r}")

    return make_study(
        agent_args=agent_args,
        benchmark=benchmark,
        logging_level=logging.INFO,
        logging_level_stdout=logging.INFO,
        suffix="pack",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a CWB task pack via AgentLab.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--env", choices=("shopping", "corpdesk"), default="shopping")
    parser.add_argument("--pack-prefix", default="shop_iccl1_")
    parser.add_argument("--agent", choices=("raw_bid", "grounded", "rag"), default="grounded")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=11,
        help="Use a deterministic shuffle for the selected task pack. Pass --shuffle-seed=-1 to disable shuffling.",
    )
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    _require_openrouter_if_needed(args.model_key)
    _check_server(args.server_url)

    os.environ.setdefault("AGENTLAB_EXP_ROOT", args.exp_root)

    task_ids = select_pack_task_ids(args.pack_prefix, env=args.env)
    if args.shuffle_seed >= 0:
        task_ids = shuffled_task_ids(task_ids, args.shuffle_seed)

    LOGGER.info("Selected task order: %s", ", ".join(task_ids))

    study = build_pack_study(
        server_url=args.server_url,
        task_ids=task_ids,
        agent_name=args.agent,
        model_key=args.model_key,
        max_steps=args.max_steps,
        headless=args.headless,
    )

    study.run(
        n_jobs=1,
        parallel_backend="sequential",
        strict_reproducibility=False,
        n_relaunch=1,
        exp_root=args.exp_root,
    )

    _, summary_df, _ = study.get_results(also_save=True)
    print(f"Task order: {task_ids}")
    print(f"Study directory: {study.dir}")
    print(summary_df.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
