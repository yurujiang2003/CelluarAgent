"""CLI entry point for single-task CWB smoke tests through AgentLab."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import requests

from cwb.agentlab._bootstrap import ensure_agentlab_available
from cwb.agentlab.agents.minimal_agent import (
    DEFAULT_MODEL_KEY,
    TEST_MODEL_KEY,
    CWBMinimalGroundedAgentArgs,
    CWBRawBidSmokeAgentArgs,
)
from cwb.agentlab.agents.rag_agent import CWBRAGAgentArgs
from cwb.agentlab.benchmark import make_single_task_smoke_benchmark
from cwb.server.api import internal_api_headers

ensure_agentlab_available()


LOGGER = logging.getLogger(__name__)


def _check_server(server_url: str) -> None:
    response = requests.post(
        f"{server_url.rstrip('/')}/api/reset",
        params={"full": "true"},
        headers=internal_api_headers(),
        timeout=10,
    )
    response.raise_for_status()


def _require_openrouter_if_needed(model_key: str) -> None:
    if model_key == TEST_MODEL_KEY:
        return
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for non-test smoke runs. "
            f"Use --model-key {TEST_MODEL_KEY} for an offline engineering smoke."
        )


def build_study(
    server_url: str,
    task_id: str,
    agent_name: str,
    model_key: str,
    max_steps: int,
    headless: bool,
):
    from agentlab.experiments.study import make_study

    benchmark = make_single_task_smoke_benchmark(
        server_url=server_url,
        task_id=task_id,
        max_steps=max_steps,
        headless=headless,
    )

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
        suffix="smoke",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single-task CWB smoke study via AgentLab.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--task-id", default="cwb.shop_iccl1_001")
    parser.add_argument("--agent", choices=("raw_bid", "grounded", "rag"), default="raw_bid")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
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

    study = build_study(
        server_url=args.server_url,
        task_id=args.task_id,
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
    print(f"Study directory: {study.dir}")
    print(summary_df.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
