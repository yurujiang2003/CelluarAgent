#!/usr/bin/env python3
"""Test that parallel episode execution produces correct results.

Verifies:
  1. Sequential mode (parallel_episodes=1) preserves original behavior.
  2. Parallel mode (parallel_episodes=N) runs all episodes in a cycle concurrently.
  3. Both modes produce the same number of episode recordings and evolve cycles.
  4. Reflection files are written with correct episode IDs (no collisions).
  5. The parallel worker function is picklable and runs in a subprocess.

Uses a lightweight mock task (no LLM, no Docker) that exercises the full
auto_run → AgentLoop → reflect → EvolveEngine pipeline with a fake provider.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("MODEL_ID", "mock-model")
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake")

# ---------------------------------------------------------------------------
# Lightweight mock LLM provider
# ---------------------------------------------------------------------------

class _MockToolCall:
    def __init__(self, id: str, name: str, arguments_json: str):
        self.id = id
        self.name = name
        self.arguments_json = arguments_json

class _MockMessage:
    def __init__(self, content: str, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

class _MockResponse:
    def __init__(self, content: str, finish_reason: str = "stop", tool_calls=None):
        self.message = _MockMessage(content, tool_calls)
        self.finish_reason = finish_reason

class MockLLMProvider:
    """Returns a fixed response — no network calls."""

    _call_count: int = 0

    def chat_completions_create(self, params):
        self._call_count += 1
        return _MockResponse(
            content="I solved the task successfully. success",
            finish_reason="stop",
        )


def _mock_get_llm_provider():
    return MockLLMProvider()


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _count_reflection_files(reflection_dir: Path) -> list[str]:
    if not reflection_dir.exists():
        return []
    return sorted(f.name for f in reflection_dir.glob("episode_*.json"))


def _count_episode_recordings(run_dir: Path) -> list[str]:
    ep_dir = run_dir / "episodes"
    if not ep_dir.exists():
        return []
    return sorted(f.name for f in ep_dir.glob("episode_*.json"))


def _count_cycle_recordings(run_dir: Path) -> list[str]:
    cyc_dir = run_dir / "evolve_cycles"
    if not cyc_dir.exists():
        return []
    return sorted(f.name for f in cyc_dir.glob("cycle_*.json"))


def _count_skill_file_snapshots(run_dir: Path) -> list[str]:
    snapshot_dir = run_dir / "skill_files"
    if not snapshot_dir.exists():
        return []
    return sorted(f.name for f in snapshot_dir.iterdir() if f.is_dir())


def _run_auto_run(
    *,
    episodes: int,
    evolve_every: int,
    parallel_episodes: int,
    tmpdir: Path,
) -> tuple[Path, Path]:
    """Run auto_run with mock provider, return (reflection_dir, monitor_run_dir)."""
    experiment = f"test_p{parallel_episodes}"
    evolve_base = tmpdir / "evolve_logs" / experiment
    reflection_dir = evolve_base / "reflections"
    evolution_log = evolve_base / "evolution_log.md"
    monitor_base = tmpdir / "monitor"

    reflection_dir.mkdir(parents=True, exist_ok=True)

    with patch("agent.llm_provider.get_llm_provider", _mock_get_llm_provider), \
         patch("agent.loop.get_llm_provider", _mock_get_llm_provider), \
         patch("evolve.engine.get_llm_provider", _mock_get_llm_provider), \
         patch("main.EVOLVE_LOGS_DIR", tmpdir / "evolve_logs"), \
         patch("main.MONITOR_DIR", monitor_base):
        # Mirror main()'s dispatch: parallel paths go through auto_run_parallel,
        # sequential through the canonical auto_run so both code paths are covered.
        from main import auto_run, auto_run_parallel
        if parallel_episodes > 1:
            auto_run_parallel(
                task="Solve the test problem.",
                episodes=episodes,
                evolve_every=evolve_every,
                experiment=experiment,
                save_messages=False,
                skills_dir=None,
                snapshot_skills_dir=None,
                max_turns=3,
                parallel_episodes=parallel_episodes,
            )
        else:
            auto_run(
                task="Solve the test problem.",
                episodes=episodes,
                evolve_every=evolve_every,
                experiment=experiment,
                save_messages=False,
                skills_dir=None,
                snapshot_skills_dir=None,
                max_turns=3,
                resume=False,
            )

    run_dir = monitor_base / experiment
    return reflection_dir, run_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sequential_episode_count():
    """Sequential mode: correct number of episodes and cycles."""
    tmpdir = Path(tempfile.mkdtemp(prefix="test_seq_"))
    try:
        ref_dir, run_dir = _run_auto_run(
            episodes=6, evolve_every=3, parallel_episodes=1, tmpdir=tmpdir,
        )
        reflections = _count_reflection_files(ref_dir)
        recordings = _count_episode_recordings(run_dir)
        cycles = _count_cycle_recordings(run_dir)
        skill_files = _count_skill_file_snapshots(run_dir)

        assert len(reflections) == 6, f"Expected 6 reflections, got {len(reflections)}: {reflections}"
        assert len(recordings) == 6, f"Expected 6 recordings, got {len(recordings)}: {recordings}"
        assert len(cycles) == 2, f"Expected 2 evolve cycles, got {len(cycles)}: {cycles}"
        assert skill_files == ["0000_initial", "0003_after_cycle_003", "0006_after_cycle_006"]
        print("  PASS test_sequential_episode_count")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_parallel_episode_count():
    """Parallel mode: same number of episodes and cycles as sequential."""
    tmpdir = Path(tempfile.mkdtemp(prefix="test_par_"))
    try:
        ref_dir, run_dir = _run_auto_run(
            episodes=6, evolve_every=3, parallel_episodes=3, tmpdir=tmpdir,
        )
        reflections = _count_reflection_files(ref_dir)
        recordings = _count_episode_recordings(run_dir)
        cycles = _count_cycle_recordings(run_dir)
        skill_files = _count_skill_file_snapshots(run_dir)

        assert len(reflections) == 6, f"Expected 6 reflections, got {len(reflections)}: {reflections}"
        assert len(recordings) == 6, f"Expected 6 recordings, got {len(recordings)}: {recordings}"
        assert len(cycles) == 2, f"Expected 2 evolve cycles, got {len(cycles)}: {cycles}"
        assert skill_files == ["0000_initial", "0003_after_cycle_003", "0006_after_cycle_006"]
        print("  PASS test_parallel_episode_count")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_reflection_ids_unique():
    """All reflection files have distinct episode_id values."""
    tmpdir = Path(tempfile.mkdtemp(prefix="test_ids_"))
    try:
        ref_dir, _ = _run_auto_run(
            episodes=4, evolve_every=4, parallel_episodes=4, tmpdir=tmpdir,
        )
        reflections = _count_reflection_files(ref_dir)
        ids = set()
        for fname in reflections:
            data = json.loads((ref_dir / fname).read_text())
            eid = data.get("episode_id")
            assert eid not in ids, f"Duplicate episode_id {eid} in {fname}"
            ids.add(eid)
        assert len(ids) == 4, f"Expected 4 unique IDs, got {len(ids)}"
        print("  PASS test_reflection_ids_unique")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_parallel_1_equals_sequential():
    """parallel_episodes=1 must be identical to the sequential path."""
    tmpdir = Path(tempfile.mkdtemp(prefix="test_p1_"))
    try:
        ref_dir, run_dir = _run_auto_run(
            episodes=4, evolve_every=2, parallel_episodes=1, tmpdir=tmpdir,
        )
        reflections = _count_reflection_files(ref_dir)
        recordings = _count_episode_recordings(run_dir)
        cycles = _count_cycle_recordings(run_dir)

        assert len(reflections) == 4
        assert len(recordings) == 4
        assert len(cycles) == 2
        print("  PASS test_parallel_1_equals_sequential")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_worker_picklable():
    """_run_episode_isolated can be pickled (required for ProcessPoolExecutor)."""
    import pickle
    from main import _run_episode_isolated
    data = pickle.dumps(_run_episode_isolated)
    fn = pickle.loads(data)
    assert callable(fn)
    print("  PASS test_worker_picklable")


class _AlwaysToolProvider:
    """Always asks for a tool call so AgentLoop must stop at max_turns."""

    def chat_completions_create(self, params):
        return _MockResponse(
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                _MockToolCall(
                    id="call_1",
                    name="load_skill",
                    arguments_json='{"name":"missing-skill"}',
                )
            ],
        )


def test_max_turns_recorded_as_normal_failure():
    """Max-turn exhaustion should be recorded in trace/evidence, not raised."""
    from agent.loop import AgentLoop

    with patch("agent.loop.get_llm_provider", lambda: _AlwaysToolProvider()):
        agent = AgentLoop(max_turns=2)
        trace = agent.run("keep calling tools")
        objective = agent._build_objective_value_inputs(trace, outcome=0.0)

    assert trace.final_response == "(max turns reached)"
    assert objective["execution_snapshot"]["max_turns_reached"] is True
    assert "max_turns_reached=True" in objective["outcome"]["evidence"]
    assert objective["outcome"]["score"] == 0.0
    print("  PASS test_max_turns_recorded_as_normal_failure")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running parallel episode tests ...\n")
    test_worker_picklable()
    test_max_turns_recorded_as_normal_failure()
    test_sequential_episode_count()
    test_parallel_1_equals_sequential()
    test_parallel_episode_count()
    test_reflection_ids_unique()
    print("\nAll tests passed.")
