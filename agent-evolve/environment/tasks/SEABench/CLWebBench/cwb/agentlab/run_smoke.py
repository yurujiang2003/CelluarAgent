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
from cwb.agentlab.agents.ovoskill_agent import CWBOvOSkillAgentArgs
from cwb.agentlab.benchmark import make_single_task_smoke_benchmark
from cwb.server.api import internal_api_headers

ensure_agentlab_available()


LOGGER = logging.getLogger(__name__)


def _server_api_timeout_seconds() -> float:
    return float(os.environ.get("CWB_SERVER_API_TIMEOUT_SECONDS", "30"))


def _check_server(server_url: str) -> None:
    response = requests.post(
        f"{server_url.rstrip('/')}/api/reset",
        params={"full": "true"},
        headers=internal_api_headers(),
        timeout=_server_api_timeout_seconds(),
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
    avg_step_timeout: int,
    cognitive_mode: str,
    enabled_organs: str,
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
    elif agent_name == "ovoskill":
        agent_args = CWBOvOSkillAgentArgs(
            model_key=model_key,
            cognitive_mode=cognitive_mode,
            enabled_organs=enabled_organs,
        )
    else:
        raise ValueError(f"Unknown agent={agent_name!r}")

    study = make_study(
        agent_args=agent_args,
        benchmark=benchmark,
        logging_level=logging.INFO,
        logging_level_stdout=logging.INFO,
        suffix="smoke",
    )
    study.avg_step_timeout = avg_step_timeout
    return study


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single-task CWB smoke study via AgentLab.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--task-id", default="cwb.shop_iccl1_001")
    parser.add_argument("--agent", choices=("raw_bid", "grounded", "ovoskill"), default="raw_bid")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--avg-step-timeout", type=int, default=180)
    parser.add_argument("--cognitive-mode", choices=("swdv", "swdv_partial", "no_swdv"), default="swdv")
    parser.add_argument(
        "--enabled-organs",
        default="sense,world_model,decide,value",
        help="Comma-separated SWDV organs used with --cognitive-mode=swdv_partial.",
    )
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
        avg_step_timeout=args.avg_step_timeout,
        cognitive_mode=args.cognitive_mode,
        enabled_organs=args.enabled_organs,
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
