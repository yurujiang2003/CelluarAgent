from __future__ import annotations

# Mirror gepa_repro: re-export the shared BenchmarkAdapter so evoprompt code
# uses the same agent-evolve runtime bridge as GEPA / TextGrad.
from textgrad_repro.benchmark_adapters import (
    BenchmarkAdapter,
    EpisodeResult,
    cleanup_orphan_swebench_containers,
    make_adapter,
    run_episodes_for_prompt,
)


__all__ = [
    "BenchmarkAdapter",
    "EpisodeResult",
    "cleanup_orphan_swebench_containers",
    "make_adapter",
    "run_episodes_for_prompt",
]
