#!/usr/bin/env python3
"""Backwards-compatible shim — re-export ``main.py``.

Historically the SWE-Bench-specific entry lived here so we could iterate on
parallel runners without colliding with ``main.py`` merges. The parallel
path now lives in ``main.py`` itself (gated behind ``--parallel-episodes>1``),
so this file is just a redirect to keep ``python swe_main.py ...`` invocations
working.
"""
from main import (  # noqa: F401  (re-export for compatibility)
    _Checkpoint,
    _LiveDashboard,
    _cleanup_orphan_containers,
    _collect_futures_safe,
    _run_episode_eval_only,
    _run_episode_isolated,
    auto_run,
    auto_run_parallel,
    eval_run,
    eval_run_parallel,
    main,
    single_episode,
)

if __name__ == "__main__":
    main()
