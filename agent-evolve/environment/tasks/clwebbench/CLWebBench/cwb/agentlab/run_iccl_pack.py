"""CLI entry point for persistent-context ICCL task-pack runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cwb.agentlab.agents.minimal_agent import DEFAULT_MODEL_KEY
from cwb.agentlab.iccl_runner import run_contextual_pack


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a persistent-context ICCL task pack.")
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--env", choices=("shopping", "corpdesk"), default="shopping")
    parser.add_argument("--pack-prefix", default="shop_iccl1_")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shuffle-seed", type=int, default=11)
    parser.add_argument("--agent-kind", choices=("contextual", "rag"), default="contextual")
    parser.add_argument("--history-policy", choices=("iso", "k", "full"), default="k")
    parser.add_argument("--history-k", type=int, default=10)
    parser.add_argument("--history-axtree-max-lines", type=int, default=80)
    parser.add_argument("--reward-mode", choices=("binary", "fractional"), default="binary")
    parser.add_argument("--wcr-window", type=int, default=5)
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_contextual_pack(
        server_url=args.server_url,
        env_name=args.env,
        pack_prefix=args.pack_prefix,
        model_key=args.model_key,
        max_steps=args.max_steps,
        headless=args.headless,
        shuffle_seed=args.shuffle_seed,
        exp_root=args.exp_root,
        agent_kind=args.agent_kind,
        history_policy=args.history_policy,
        history_k=args.history_k,
        history_axtree_max_lines=args.history_axtree_max_lines,
        reward_mode=args.reward_mode,
        wcr_window=args.wcr_window,
        run_name=args.run_name,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
