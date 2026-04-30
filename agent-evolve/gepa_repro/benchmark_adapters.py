from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from textgrad_repro.benchmark_adapters import (
    BenchmarkAdapter,
    EpisodeResult,
    cleanup_orphan_swebench_containers,
    make_adapter as _make_adapter,
    run_episodes_for_prompt,
)


@dataclass(frozen=True)
class BenchmarkExample:
    pool: str
    episode_index: int
    task_key: str


def build_examples(
    adapter: BenchmarkAdapter,
    pool: str,
    count: int,
    *,
    start_episode: int = 1,
) -> list[BenchmarkExample]:
    return [
        BenchmarkExample(
            pool=pool,
            episode_index=ep,
            task_key=adapter.task_key_for_episode(pool, ep),
        )
        for ep in range(start_episode, start_episode + count)
    ]


def make_adapter(name: str, *, cl_env: str, cl_train_size: int, cl_eval_size: int, seed: int) -> BenchmarkAdapter:
    return _make_adapter(
        name,
        cl_env=cl_env,
        cl_train_size=cl_train_size,
        cl_eval_size=cl_eval_size,
        seed=seed,
    )


__all__ = [
    "BenchmarkAdapter",
    "BenchmarkExample",
    "EpisodeResult",
    "build_examples",
    "cleanup_orphan_swebench_containers",
    "make_adapter",
    "run_episodes_for_prompt",
    "Path",
]
