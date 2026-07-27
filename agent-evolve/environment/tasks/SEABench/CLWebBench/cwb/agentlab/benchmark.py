"""Platform-native benchmark builders for running CWB inside AgentLab."""

from __future__ import annotations

import inspect
import types
from typing import Iterable

import bgym
import pandas as pd
from browsergym.core.action.highlevel import HighLevelActionSet

from cwb.browsergym import register_all


def submit(message: str = ""):
    """
    Finish the task and hand control back to the evaluator.

    Examples:
        submit("Done")
    """
    # `send_message_to_user` is injected by browsergym’s env.step at action
    # execution time (see BrowserEnv.pre_step). Call it directly rather than
    # the chat-subset wrapper `send_msg_to_user`, which is only in scope when
    # the "chat" action subset is included — our subsets are
    # (bid, nav, tab, infeas, custom).
    send_message_to_user(message or "Done")


class CWBHighLevelActionSetArgs(bgym.HighLevelActionSetArgs):
    """BrowserGym args wrapper that adds CWB's task-finish action."""

    def make_action_set(self):
        return HighLevelActionSet(
            subsets=self.subsets,
            custom_actions=[submit],
            multiaction=self.multiaction,
            strict=self.strict,
            retry_with_force=self.retry_with_force,
            demo_mode=self.demo_mode,
        )


DEFAULT_ACTION_SET_ARGS = CWBHighLevelActionSetArgs(
    subsets=("bid", "nav", "tab", "infeas", "custom"),
    multiaction=False,
    strict=False,
    retry_with_force=False,
    demo_mode="off",
)


def _empty_dependency_graph_over_tasks(self):
    return {env_args.task_name: [] for env_args in self.env_args_list}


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

    kwargs = {
        "name": "cwb_custom",
        "high_level_action_set_args": DEFAULT_ACTION_SET_ARGS,
        "is_multi_tab": False,
        "env_args_list": env_args_list,
        "backends": [],
        "task_metadata": task_metadata,
    }
    if "supports_parallel_seeds" in inspect.signature(bgym.Benchmark).parameters:
        kwargs["supports_parallel_seeds"] = True
    benchmark = bgym.Benchmark(**kwargs)
    if not hasattr(benchmark, "supports_parallel_seeds"):
        benchmark.supports_parallel_seeds = True
    if not hasattr(benchmark, "dependency_graph_over_tasks"):
        benchmark.dependency_graph_over_tasks = types.MethodType(
            _empty_dependency_graph_over_tasks,
            benchmark,
        )
    return benchmark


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
