from __future__ import annotations

"""Compatibility shim.

Historically baselines imported adapters from ``textgrad_repro.benchmark_adapters``.
The shared implementation now lives in ``environment.benchmark_adapters``
(relocated when baseline packages were cleaned up for review). Re-export the
public API so restored ``*_repro`` packages keep working unchanged.
"""

from environment.benchmark_adapters import (  # noqa: F401
    AlpacaEval2Adapter,
    AlpacaEvalAdapter,
    BenchmarkAdapter,
    EpisodeResult,
    IFBenchAdapter,
    OmniMathAdapter,
    SEABenchAdapter,
    SWEBenchAdapter,
    TerminalBenchAdapter,
    cleanup_orphan_swebench_containers,
    extract_last_env_step_result,
    make_adapter,
    run_episodes_for_prompt,
    summarize_trace,
    temporary_environ,
)

# Pre-rename alias used by older baseline scripts / docs.
CLWebBenchAdapter = SEABenchAdapter

__all__ = [
    "AlpacaEval2Adapter",
    "AlpacaEvalAdapter",
    "BenchmarkAdapter",
    "CLWebBenchAdapter",
    "EpisodeResult",
    "IFBenchAdapter",
    "OmniMathAdapter",
    "SEABenchAdapter",
    "SWEBenchAdapter",
    "TerminalBenchAdapter",
    "cleanup_orphan_swebench_containers",
    "extract_last_env_step_result",
    "make_adapter",
    "run_episodes_for_prompt",
    "summarize_trace",
    "temporary_environ",
]
