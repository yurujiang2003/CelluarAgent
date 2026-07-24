from __future__ import annotations

# Mirror reflexion_repro / evoprompt_repro: re-export the shared
# BenchmarkAdapter so few-shots code uses the same agent-evolve runtime
# bridge as the other baselines (no duplication, same SWE-Bench fixes).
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
