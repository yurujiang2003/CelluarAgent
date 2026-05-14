"""Platform-native benchmark builders for running CWB inside AgentLab."""

from __future__ import annotations

from typing import Iterable

import bgym
import pandas as pd

from cwb.browsergym import register_all


DEFAULT_ACTION_SET_ARGS = bgym.HighLevelActionSetArgs(
    subsets=("bid", "nav", "tab", "infeas", "submit"),
    multiaction=False,
    strict=False,
    retry_with_force=False,
    demo_mode="off",
)


def make_cwb_benchmark(
    server_url: str,
    task_ids: Iterable[str],
    max_steps: int,
    headless: bool,
    task_seed: int = 0,
) -> bgym.Benchmark:
    """Build a CWB benchmark object directly, without patching AgentLab globals."""

    task_ids = list(task_ids)
    if not task_ids:
        raise ValueError("task_ids must contain at least one CWB task.")

    register_all(server_url)

    env_args_list = [
        bgym.EnvArgs(
            task_name=task_id,
            task_seed=task_seed,
            max_steps=max_steps,
            headless=headless,
        )
        for task_id in task_ids
    ]

    task_metadata = pd.DataFrame([{"task_name": task_id} for task_id in sorted(set(task_ids))])

    return bgym.Benchmark(
        name="cwb_custom",
        high_level_action_set_args=DEFAULT_ACTION_SET_ARGS,
        is_multi_tab=False,
        supports_parallel_seeds=True,
        env_args_list=env_args_list,
        backends=[],
        task_metadata=task_metadata,
    )


def make_single_task_smoke_benchmark(
    server_url: str,
    task_id: str = "cwb.shop_iccl1_001",
    max_steps: int = 25,
    headless: bool = True,
) -> bgym.Benchmark:
    """Convenience wrapper for the first CWB engineering smoke test."""

    benchmark = make_cwb_benchmark(
        server_url=server_url,
        task_ids=[task_id],
        max_steps=max_steps,
        headless=headless,
        task_seed=0,
    )
    benchmark.name = "cwb_smoke"
    return benchmark
