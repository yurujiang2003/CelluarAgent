#!/usr/bin/env python3
"""
main.py — Single entry point for the Self-Evolving Agent.

Modes:
    python main.py                          # interactive REPL
    python main.py --task "do something"    # single episode
    python main.py --evolve --episodes 20   # auto-run with evolution
    python main.py --eval --episodes 20     # frozen-skill evaluation

Parallel mode (opt-in via ``--parallel-episodes N`` with N > 1) runs episodes
inside an evolve cycle concurrently, with a live status dashboard and crash-
safe Docker cleanup. It is enabled per-launch and used by the SWE-Bench
training/eval scripts. When ``--parallel-episodes`` is omitted (or 1) the
behaviour is identical to the original sequential ``auto_run`` / ``eval_run``.
"""
from __future__ import annotations

import argparse
import json as _json
import multiprocessing
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(override=os.getenv("CELLULAR_DOTENV_OVERRIDE", "1") == "1")

from agent.cognitive_config import (
    ALLOWED_MODES,
    MODE_FULL_SWDV,
    MODE_NO_SWDV,
    MODE_PARTIAL_SWDV,
    SWDV_ORGANS,
    CognitiveConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent
EVOLVE_LOGS_DIR = PROJECT_ROOT / "evolve" / "logs"
MONITOR_DIR = PROJECT_ROOT / "monitor" / "raw_logs"


def _build_cognitive_config(
    mode: str | None,
    enabled_organs_csv: str | None,
) -> CognitiveConfig:
    """Translate CLI flags into a :class:`CognitiveConfig` instance."""
    mode = (mode or MODE_FULL_SWDV).strip().lower()
    if mode not in ALLOWED_MODES:
        raise SystemExit(
            f"--cognitive-mode={mode!r} is invalid; expected one of {ALLOWED_MODES}."
        )
    if mode == MODE_NO_SWDV:
        return CognitiveConfig.no_swdv()
    if mode == MODE_PARTIAL_SWDV:
        organs = [
            s.strip().lower()
            for s in (enabled_organs_csv or "").split(",")
            if s.strip()
        ]
        if not organs:
            raise SystemExit(
                "--cognitive-mode=swdv_partial requires --enabled-organs "
                f"to list at least one of {SWDV_ORGANS}."
            )
        unknown = [o for o in organs if o not in SWDV_ORGANS]
        if unknown:
            raise SystemExit(
                f"--enabled-organs contains unknown organ(s): {unknown}. "
                f"Allowed organs: {SWDV_ORGANS}."
            )
        return CognitiveConfig.swdv_partial(organs)
    return CognitiveConfig.default()


def _resolve_experiment_paths(experiment: str | None) -> tuple[Path, Path]:
    """Return (reflection_dir, evolution_log) isolated per experiment."""
    if experiment:
        base = EVOLVE_LOGS_DIR / experiment
        return base / "reflections", base / "evolution_log.md"
    return EVOLVE_LOGS_DIR / "reflections", EVOLVE_LOGS_DIR / "evolution_log.md"


def _max_numeric_suffix(directory: Path, glob_pattern: str) -> int:
    """Largest integer N across files matching ``<prefix>_N.<ext>`` (e.g.
    ``episode_007.json``) in ``directory``. Returns 0 if the directory is
    missing or no files match. Used to make experiment runs restart-idempotent.
    """
    if not directory.exists():
        return 0
    best = 0
    for p in directory.glob(glob_pattern):
        try:
            best = max(best, int(p.stem.split("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return best


def repl(cognitive_config: CognitiveConfig | None = None):
    from agent import AgentLoop
    agent = AgentLoop(cognitive_config=cognitive_config)
    print(f"Model: {os.getenv('MODEL_ID', 'gpt-4o')}")
    print(f"Skills: {len(agent.loader.skills)} ({', '.join(agent.loader.skills) or 'none'})")
    if cognitive_config and not cognitive_config.is_default:
        print(f"Cognitive config: {cognitive_config.to_dict()}")
    print("Type 'q' to quit.\n")

    history: list[dict] = []
    while True:
        try:
            query = input("\033[36magent >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", "quit", ""):
            break
        history.append({"role": "user", "content": query})
        print(f"\n{agent.chat(history)}\n")


def single_episode(
    task: str,
    max_turns: int = 50,
    cognitive_config: CognitiveConfig | None = None,
):
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    runtime_handler = resolve_runtime_task(task)
    episode_task = runtime_handler.build_episode_task(1) if runtime_handler else task

    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    skill_loader = (
        SkillLoader(skills_dir=_SKILLS_DIR, cognitive_config=cognitive_config)
        if _SKILLS_DIR else None
    )
    agent = AgentLoop(
        skill_loader=skill_loader,
        environment_runtime=env_rt,
        max_turns=max_turns,
        cognitive_config=cognitive_config,
    )
    trace = agent.run(episode_task)
    print(f"\n--- Final Response ---\n{trace.final_response}")


def eval_run(
    task: str,
    episodes: int,
    experiment: str | None = None,
    skills_dir: Path | None = None,
    max_turns: int = 50,
    cognitive_config: CognitiveConfig | None = None,
):
    """Run frozen-skill evaluation: no reflection, no evolution, no skill writes."""
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    runtime_handler = resolve_runtime_task(task)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    skill_loader = (
        SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
        if skills_dir else None
    )
    agent = AgentLoop(
        skill_loader=skill_loader,
        environment_runtime=env_rt,
        max_turns=max_turns,
        preload_skill_layer="learned" if skills_dir else None,
        cognitive_config=cognitive_config,
    )

    recorder = None
    if experiment:
        from monitor.collector import ExperimentRecorder
        recorder = ExperimentRecorder(
            experiment_name=experiment,
            base_dir=MONITOR_DIR,
            config={
                "task": task,
                "mode": "eval",
                "episodes": episodes,
                "model": os.getenv("MODEL_ID", "gpt-4o"),
                "max_turns": max_turns,
                "skills_dir": str(skills_dir) if skills_dir else None,
                "cognitive_config": (cognitive_config or agent.cognitive_config).to_dict(),
            },
        )

    print("  Mode: eval only (frozen skills)")
    print(f"  Episodes: {episodes}")
    print(f"  Skills dir: {skills_dir or '(default)'}")
    print(f"  Max turns per episode: {max_turns}")

    scores: list[float] = []
    for ep in range(1, episodes + 1):
        print(f"\n{'=' * 60}\nEval episode {ep}/{episodes}\n{'=' * 60}")
        ep_start = time.time()
        episode_task = runtime_handler.build_episode_task(ep) if runtime_handler else task
        trace = agent.run(episode_task)
        outcome = runtime_handler.extract_outcome(trace) if runtime_handler else None
        score = float(outcome or 0.0)
        scores.append(score)

        status_line = runtime_handler.format_episode_status(trace) if runtime_handler else None
        if status_line:
            print(f"  {status_line}")
        print(f"  Score: {score:.4f}")

        if recorder:
            reflection_stub = {
                "outcome": {
                    "success": score >= 0.5,
                    "score": score,
                    "source": "benchmark",
                },
                "skills_loaded": trace.skills_loaded,
                "mode": "eval",
            }
            recorder.record_episode(ep, trace.to_dict(), reflection_stub, time.time() - ep_start)

    avg = sum(scores) / len(scores) if scores else 0.0
    print(f"\n{'=' * 60}")
    print(f"Eval done. Average score: {avg:.4f} ({sum(scores):.1f}/{len(scores)})")
    if recorder:
        recorder.finalize()
        print(f"Monitor logs → {recorder.run_dir}")


def auto_run(
    task: str,
    episodes: int,
    evolve_every: int,
    experiment: str | None = None,
    save_messages: bool = False,
    skills_dir: Path | None = None,
    snapshot_skills_dir: Path | None = None,
    max_turns: int = 50,
    resume: bool = False,
    cognitive_config: CognitiveConfig | None = None,
):
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from evolve import EvolveEngine
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    cognitive_config = cognitive_config or CognitiveConfig.default()

    reflection_dir, evolution_log = _resolve_experiment_paths(experiment)

    last_saved_ep = _max_numeric_suffix(reflection_dir, "episode_*.json")
    if resume and last_saved_ep == 0:
        raise SystemExit(
            f"--resume: no saved reflections under {reflection_dir}. "
            "Check --experiment for typos, or drop --resume to start fresh."
        )
    if resume and episodes <= last_saved_ep:
        raise SystemExit(
            f"--resume: --episodes={episodes} is not past the last saved "
            f"episode ({last_saved_ep}). Raise --episodes or drop --resume."
        )
    if not resume and last_saved_ep > 0:
        # Fail loud rather than silently partial-overwrite. Episode files up
        # to ``episodes`` would be rewritten but anything past that would
        # remain on disk, feeding stale entries to evolve's reflection reads.
        raise SystemExit(
            f"Experiment {experiment!r} already has {last_saved_ep} reflections "
            f"under {reflection_dir}. Pass --resume to continue, pick a new "
            f"--experiment, or remove the directory by hand if you want to overwrite."
        )
    start_episode = last_saved_ep + 1 if resume else 1

    recorder = None
    if experiment:
        from monitor.collector import ExperimentRecorder
        cycles_dir = MONITOR_DIR / experiment / "evolve_cycles"
        initial_cycle_id = _max_numeric_suffix(cycles_dir, "cycle_*.json") if resume else 0
        recorder = ExperimentRecorder(
            experiment_name=experiment,
            base_dir=MONITOR_DIR,
            config={
                "task": task,
                "episodes": episodes,
                "evolve_every": evolve_every,
                "model": os.getenv("MODEL_ID", "gpt-4o"),
                "max_turns": max_turns,
                "cognitive_config": cognitive_config.to_dict(),
            },
            save_messages=save_messages,
            initial_cycle_id=initial_cycle_id,
            resume=resume,
            resume_info=(
                {"last_saved_episode": last_saved_ep, "start_episode": start_episode}
                if resume else None
            ),
        )

    runtime_handler = resolve_runtime_task(task)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    loader = (
        SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
        if skills_dir else None
    )
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=reflection_dir,
        max_turns=max_turns,
        cognitive_config=cognitive_config,
    )
    engine = EvolveEngine(
        skill_loader=agent.loader,
        reflection_dir=reflection_dir,
        evolution_log=evolution_log,
        k=evolve_every,
        cognitive_config=cognitive_config,
    )

    if resume:
        print(f"  Resume: continuing from episode {start_episode} (last saved: {last_saved_ep}).")

    print(f"  Reflections → {reflection_dir}")
    print(f"  Evolution log → {evolution_log}")
    print(f"  Max turns per episode: {max_turns}")

    # Skip the `initial` skill snapshot on resume so the original seq=0
    # baseline isn't overwritten by the post-cycle skill state.
    if recorder and start_episode == 1:
        recorder.snapshot_skills("initial", agent.loader.skills, seq=0)
        recorder.snapshot_skill_files(agent.loader.skills_dir, "initial", seq=0)

    for ep in range(start_episode, episodes + 1):
        print(f"\n{'=' * 60}\nEpisode {ep}/{episodes}\n{'=' * 60}")

        ep_start = time.time()
        episode_task = runtime_handler.build_episode_task(ep) if runtime_handler else task

        trace = agent.run(episode_task)
        if runtime_handler:
            outcome = runtime_handler.extract_outcome(trace)
            extra_evidence = (
                runtime_handler.build_evidence(trace)
                if runtime_handler.build_evidence else None
            )
            reflection = agent.reflect(trace, outcome=outcome, extra_evidence=extra_evidence, episode_id=ep)
            status_line = runtime_handler.format_episode_status(trace)
            if status_line:
                print(f"  {status_line}")
        else:
            reflection = agent.reflect(trace, episode_id=ep)
        ep_duration = time.time() - ep_start

        print(f"  Outcome: {reflection.get('outcome', '?')}")

        if recorder:
            recorder.record_episode(ep, trace.to_dict(), reflection, ep_duration)

        if ep % evolve_every == 0:
            print(f"\n--- Evolution Cycle (after episode {ep}) ---")
            cycle_start = time.time()
            test_kwargs = {}
            if runtime_handler and runtime_handler.build_validation_tasks and runtime_handler.score_trace:
                val_tasks = runtime_handler.build_validation_tasks(ep)
                baseline_scores: list[float] = []
                for t in val_tasks:
                    baseline_scores.append(float(runtime_handler.score_trace(agent.run(t))))
                test_kwargs = {
                    "validation_tasks": val_tasks,
                    "baseline_scores": baseline_scores,
                    "score_fn": runtime_handler.score_trace,
                }

            result = engine.cycle(**test_kwargs)
            cycle_duration = time.time() - cycle_start

            print(f"  Result: {result['result']}")
            agent.reload()

            if recorder:
                recorder.record_evolve_cycle(ep, result, cycle_duration)
                recorder.snapshot_skills(f"after_cycle_{ep:03d}", agent.loader.skills, seq=ep)
                recorder.snapshot_skill_files(
                    agent.loader.skills_dir, f"after_cycle_{ep:03d}", seq=ep
                )

    if recorder:
        recorder.finalize()

    if snapshot_skills_dir is not None:
        snapshot_skills_dir.parent.mkdir(parents=True, exist_ok=True)
        if snapshot_skills_dir.exists():
            shutil.rmtree(snapshot_skills_dir)
        shutil.copytree(agent.loader.skills_dir, snapshot_skills_dir)
        print(f"Skills snapshot → {snapshot_skills_dir}")

    print(f"\n{'=' * 60}")
    print(f"Done. {episodes} episodes. Skills: {list(agent.loader.skills.keys())}")
    if recorder:
        print(f"Monitor logs → {recorder.run_dir}")


# ---------------------------------------------------------------------------
# Parallel mode (opt-in via ``--parallel-episodes`` > 1)
#
# Everything below — including ``auto_run_parallel`` and ``eval_run_parallel``
# — is only reached when the caller explicitly asks for parallel execution,
# so the sequential ``auto_run`` / ``eval_run`` paths above remain the
# canonical default for non-SWE-Bench benchmarks.
# ---------------------------------------------------------------------------


class _Checkpoint:
    """Persists completed episode IDs to a JSON file for resume support."""

    def __init__(self, path: Path | None):
        self._path = path
        self._done: set[int] = set()
        self._last_evolve_cycle_ep: int = 0
        if path and path.exists():
            try:
                data = _json.loads(path.read_text())
                self._done = set(data.get("done_episodes", []))
                self._last_evolve_cycle_ep = data.get("last_evolve_cycle_ep", 0)
            except Exception:
                pass

    @property
    def done_episodes(self) -> set[int]:
        return self._done

    @property
    def last_evolve_cycle_ep(self) -> int:
        return self._last_evolve_cycle_ep

    def mark_done(self, ep: int) -> None:
        self._done.add(ep)
        self._save()

    def mark_evolve_cycle(self, ep: int) -> None:
        self._last_evolve_cycle_ep = ep
        self._save()

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(_json.dumps({
            "done_episodes": sorted(self._done),
            "last_evolve_cycle_ep": self._last_evolve_cycle_ep,
        }))


def _run_episode_isolated(
    task_name: str,
    ep: int,
    skills_dir: Path | None,
    reflection_dir: Path,
    max_turns: int,
    episode_counter_value: int,
    status_queue: Any = None,
    cognitive_config: CognitiveConfig | None = None,
) -> dict[str, Any]:
    """Run a single episode in an isolated process (used by parallel mode).

    Creates a fresh AgentLoop / EnvironmentRuntime / registry so no mutable
    state is shared with the parent or sibling workers. If ``status_queue``
    is provided, pushes ``(ep, turn, tool_name, phase)`` for the dashboard.
    """
    import io
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    def _on_tool_call(turn: int, fn_name: str) -> None:
        if status_queue is not None:
            status_queue.put((ep, turn, fn_name, "tool"))

    runtime_handler = resolve_runtime_task(task_name)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    loader = (
        SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
        if skills_dir else None
    )
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=reflection_dir,
        max_turns=max_turns,
        verbose=False,
        on_tool_call=_on_tool_call,
        cognitive_config=cognitive_config,
    )
    agent._episode_counter = episode_counter_value - 1

    _real_stdout = sys.stdout
    sys.stdout = io.StringIO()

    if status_queue is not None:
        status_queue.put((ep, 0, "-", "started"))

    ep_start = time.time()
    episode_task = runtime_handler.build_episode_task(ep) if runtime_handler else task_name

    try:
        trace = agent.run(episode_task)

        if status_queue is not None:
            status_queue.put((ep, len(trace.tool_calls_log), "-", "reflecting"))

        outcome: float | None = None
        extra_evidence: list[str] | None = None
        status_line: str | None = None
        if runtime_handler:
            outcome = runtime_handler.extract_outcome(trace)
            extra_evidence = (
                runtime_handler.build_evidence(trace)
                if runtime_handler.build_evidence else None
            )
            reflection = agent.reflect(trace, outcome=outcome, extra_evidence=extra_evidence)
            status_line = runtime_handler.format_episode_status(trace)
        else:
            reflection = agent.reflect(trace)
    finally:
        sys.stdout = _real_stdout

    ep_duration = time.time() - ep_start
    tool_log = trace.tool_calls_log
    last_tool = tool_log[-1]["tool"] if tool_log else "-"

    if status_queue is not None:
        status_queue.put((ep, len(tool_log), last_tool, "done"))

    return {
        "ep": ep,
        "trace_dict": trace.to_dict(),
        "reflection": reflection,
        "duration": ep_duration,
        "status_line": status_line,
        "tool_calls": len(tool_log),
        "last_tool": last_tool,
    }


def _run_episode_eval_only(
    task_name: str,
    ep: int,
    skills_dir: Path | None,
    max_turns: int,
    status_queue: Any = None,
    cognitive_config: CognitiveConfig | None = None,
) -> dict[str, Any]:
    """Like ``_run_episode_isolated`` but skips reflection (parallel eval)."""
    import io
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    def _on_tool_call(turn: int, fn_name: str) -> None:
        if status_queue is not None:
            status_queue.put((ep, turn, fn_name, "tool"))

    runtime_handler = resolve_runtime_task(task_name)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    loader = (
        SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
        if skills_dir else None
    )
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=None,
        max_turns=max_turns,
        verbose=False,
        on_tool_call=_on_tool_call,
        cognitive_config=cognitive_config,
    )

    _real_stdout = sys.stdout
    sys.stdout = io.StringIO()

    if status_queue is not None:
        status_queue.put((ep, 0, "-", "started"))

    ep_start = time.time()
    episode_task = runtime_handler.build_episode_task(ep) if runtime_handler else task_name

    try:
        trace = agent.run(episode_task)

        if status_queue is not None:
            status_queue.put((ep, len(trace.tool_calls_log), "-", "evaluating"))

        outcome: float | None = None
        status_line: str | None = None
        if runtime_handler:
            outcome = runtime_handler.extract_outcome(trace)
            status_line = runtime_handler.format_episode_status(trace)
        else:
            outcome = 1.0 if "success" in (trace.final_response or "").lower() else 0.0
    finally:
        sys.stdout = _real_stdout

    ep_duration = time.time() - ep_start
    tool_log = trace.tool_calls_log
    last_tool = tool_log[-1]["tool"] if tool_log else "-"

    if status_queue is not None:
        status_queue.put((ep, len(tool_log), last_tool, "done"))

    return {
        "ep": ep,
        "outcome": float(outcome) if outcome is not None else 0.0,
        "duration": ep_duration,
        "status_line": status_line,
        "tool_calls": len(tool_log),
        "last_tool": last_tool,
        "trace_dict": trace.to_dict(),
    }


def _cleanup_orphan_containers() -> None:
    """Kill leftover ``agent-evolve-swebench-*`` containers (no-op elsewhere).

    Best-effort safety net for parallel SWE-Bench batches when a worker dies
    before ``DockerSession.cleanup``. Filtered by container name prefix so it
    cannot affect non-swebench docker containers running on the host.
    """
    import subprocess as _sp
    try:
        ls = _sp.run(
            ["docker", "ps", "-q", "--filter", "name=agent-evolve-swebench"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        cids = ls.stdout.strip().splitlines()
        if cids:
            _sp.run(["docker", "kill", *cids],
                    capture_output=True, text=True, timeout=30, check=False)
    except Exception:
        pass


def _episode_timeout_seconds() -> int:
    """Per-episode hard timeout in seconds (0 = disabled, the default).

    Read from the ``EPISODE_TIMEOUT_SECONDS`` env var on every call so a
    user can override it via ``.env`` without restarting the launcher.
    Setting any positive integer enables the watchdog in
    :func:`_collect_futures_safe`; setting ``0`` (or leaving unset) is
    the historical no-timeout behaviour and adds zero overhead.
    """
    raw = (os.getenv("EPISODE_TIMEOUT_SECONDS", "") or "").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError:
        return 0
    return max(0, val)


def _force_kill_pool_workers(executor: Any) -> None:
    """SIGKILL every worker process of a ``ProcessPoolExecutor``.

    Touches ``executor._processes``, which is a CPython implementation
    detail but stable across 3.8 → 3.13 and is the only way to drop a
    *running* future on the floor (``Future.cancel()`` is a no-op once
    the worker has picked the task up). We use ``Process.kill()``
    (SIGKILL on POSIX, ``TerminateProcess`` on Windows) rather than
    ``terminate()`` because hung workers may be blocked inside a C
    call (e.g. httpx ``recv``) that ignores SIGTERM.
    """
    procs = getattr(executor, "_processes", None)
    if not procs:
        return
    for proc in list(procs.values()):
        try:
            if proc.is_alive():
                proc.kill()
        except Exception:
            # Best-effort: a worker may have died between is_alive()
            # and kill(); we just want it gone, not a tidy log.
            pass


def _stub_failed_episode_result(
    ep: int,
    err_msg: str,
    *,
    timed_out: bool = False,
) -> dict[str, Any]:
    """Shared stub-result builder for both crash and timeout paths.

    Mirrors the schema used by ``_run_episode_eval_only`` /
    ``_run_episode_isolated`` so downstream consumers (the dashboard
    finaliser, the JSON checkpoint writer, the recorder) treat it as
    a regular completed-but-failed episode.
    """
    label = "TIMEOUT" if timed_out else "FAILED"
    final = "Worker timed out" if timed_out else "Worker crashed"
    return {
        "ep": ep,
        "outcome": 0.0,
        "duration": 0.0,
        "status_line": f"{label}: {err_msg}",
        "tool_calls": 0,
        "last_tool": "-",
        "trace_dict": {
            "task": "",
            "skills_loaded": [],
            "tool_calls_log": [],
            "final_response": f"{final}: {err_msg}",
        },
        "reflection": None,
        "_error": True,
        "_timed_out": timed_out,
    }


def _collect_futures_safe(
    futures_map: dict[Any, int],
    dashboard: "_LiveDashboard | None" = None,
    *,
    executor: Any = None,
    episode_timeout: int | None = None,
) -> dict[int, dict]:
    """Collect results from futures, replacing per-worker exceptions with stubs.

    Optional per-episode hard timeout
    ---------------------------------
    When ``episode_timeout`` is a positive integer AND ``executor`` is
    a live ``ProcessPoolExecutor``, any future that has not completed
    within ``episode_timeout`` seconds of the call entry is treated as
    failed (status ``TIMEOUT``), the underlying worker is force-killed,
    and the rest of the batch can finish. ``episode_timeout=None`` (or
    ``0``) preserves the historical "wait forever" semantics — no
    overhead, no behavioural change.

    Why a *batch-relative* deadline instead of *per-future*: parent
    submits all futures back-to-back, so within ~10 ms all workers have
    started running. Tracking one ``time.time()`` at function entry is
    therefore an accurate per-episode budget for every member of the
    batch, and is much simpler than tracking per-future submit times
    (which the public ``Future`` API does not expose).
    """
    from concurrent.futures import FIRST_COMPLETED, wait

    results: dict[int, dict] = {}
    pending: set = set(futures_map.keys())

    if not pending:
        return results

    # Disabled path: identical to the original ``as_completed`` loop.
    # Kept as a separate branch so the historical behaviour has *zero*
    # extra ``wait()`` polling overhead when the watchdog is off.
    if not episode_timeout:
        for fut in as_completed(futures_map):
            b_ep = futures_map[fut]
            try:
                res = fut.result()
                results[res["ep"]] = res
            except Exception as exc:
                err_msg = str(exc).split("\n")[0][:120]
                print(f"\n  ⚠ Episode {b_ep} FAILED: {err_msg}")
                if dashboard:
                    dashboard.update(b_ep, 0, "ERROR", "done")
                results[b_ep] = _stub_failed_episode_result(b_ep, err_msg)
        return results

    # Watchdog path: poll-until-deadline.
    start = time.time()
    while pending:
        elapsed = time.time() - start
        remaining = episode_timeout - elapsed
        if remaining <= 0:
            break
        done, _still = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
        if not done:
            # ``wait`` returned because the timeout fired, not because a
            # future completed → fall through to the timeout-handling
            # block below.
            break
        for fut in done:
            b_ep = futures_map[fut]
            try:
                res = fut.result()
                results[res["ep"]] = res
            except Exception as exc:
                err_msg = str(exc).split("\n")[0][:120]
                print(f"\n  ⚠ Episode {b_ep} FAILED: {err_msg}")
                if dashboard:
                    dashboard.update(b_ep, 0, "ERROR", "done")
                results[b_ep] = _stub_failed_episode_result(b_ep, err_msg)
            pending.discard(fut)

    if pending:
        elapsed = time.time() - start
        timed_out_eps = sorted(futures_map[f] for f in pending)
        print(
            f"\n  ⚠ Per-episode timeout {episode_timeout}s exceeded; "
            f"force-killing {len(pending)} worker(s) for episodes "
            f"{timed_out_eps}"
        )
        for fut in pending:
            b_ep = futures_map[fut]
            err_msg = f"episode timeout after {elapsed:.0f}s (limit={episode_timeout}s)"
            if dashboard:
                dashboard.update(b_ep, 0, "TIMEOUT", "done")
            results[b_ep] = _stub_failed_episode_result(b_ep, err_msg, timed_out=True)
            try:
                fut.cancel()
            except Exception:
                pass
        # Force-kill the workers so the executor's __exit__ can join
        # them quickly instead of waiting on the hung HTTP read.
        if executor is not None:
            _force_kill_pool_workers(executor)

    return results


class _LiveDashboard:
    """In-place multi-line status table for parallel workers."""

    def __init__(self, episodes: list[int]):
        self._eps = episodes
        self._lock = threading.Lock()
        self._use_ansi = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self._state: dict[int, tuple[int, str, str, float]] = {
            ep: (0, "-", "pending", 0.0) for ep in episodes
        }
        self._start = time.time()
        self._lines_printed = 0

    def update(self, ep: int, turn: int, tool: str, phase: str) -> None:
        with self._lock:
            elapsed = time.time() - self._start
            self._state[ep] = (turn, tool, phase, elapsed)
            self._render()

    def _render(self) -> None:
        if not self._use_ansi:
            return

        # Clamp dashboard height to the visible terminal so we never write
        # past the bottom. If we overflow, the terminal scrolls during the
        # write and the next render's ``\033[{N}F`` (CPL) clamps to the
        # visible top — it cannot reach into the scrollback — which causes
        # each refresh to burn a few rows into scrollback and produces the
        # "a new row appears every update" symptom at high parallelism.
        #
        # Reserve 3 rows above the dashboard for the ``Cycle …`` header
        # and one pad row so the caller's ``print()`` calls (Results/
        # Evolution/etc.) don't overlap the dashboard.
        term_rows = shutil.get_terminal_size(fallback=(120, 40)).lines
        max_dashboard_rows = max(4, term_rows - 3)
        # 1 row is reserved for the summary/separator at the bottom.
        max_eps_visible = max(1, max_dashboard_rows - 1)
        visible_eps = self._eps[:max_eps_visible]
        hidden_count = len(self._eps) - len(visible_eps)

        # Cursor-up to the top of the previous render, then erase from
        # the cursor to end-of-screen. The ED ("\033[J") handles the
        # dashboard *shrinking* between renders (e.g. after a terminal
        # resize) so no stale tails linger below.
        if self._lines_printed > 0:
            sys.stdout.write(f"\033[{self._lines_printed}F\033[J")

        lines: list[str] = []
        for ep in visible_eps:
            turn, tool, phase, elapsed = self._state[ep]
            phase_icon = {
                "pending": "  ⏳",
                "started": "  🔄",
                "tool": "  🔧",
                "reflecting": "  💭",
                "done": "  ✅",
            }.get(phase, "  ?")
            tool_display = tool[:20] if tool else "-"
            line = (
                f"  ep {ep:>3d} {phase_icon} "
                f"turn {turn:>3d}  {tool_display:<20s}  "
                f"{elapsed:>5.0f}s"
            )
            # EL ("\033[K") clears trailing characters from prior renders
            # so transitions from a long tool name to a short one (e.g.
            # "load_skill" → "-") don't leave a visual residue.
            lines.append(line + "\033[K")

        done_count = sum(1 for _, _, p, _ in self._state.values() if p == "done")
        if hidden_count > 0:
            summary = (
                f"  … {hidden_count} more ep(s) hidden (terminal too short)  "
                f"[{done_count}/{len(self._eps)} done]"
            )
        else:
            summary = f"  {'─' * 50}  [{done_count}/{len(self._eps)} done]"
        lines.append(summary + "\033[K")

        output = "\n".join(lines) + "\n"
        sys.stdout.write(output)
        sys.stdout.flush()
        self._lines_printed = len(lines)

    def finalize(self) -> None:
        with self._lock:
            if self._use_ansi and self._lines_printed > 0:
                self._render()
            self._lines_printed = 0

    def drain_queue(
        self,
        q: multiprocessing.Queue,
        stop_event: threading.Event,
    ) -> None:
        while not stop_event.is_set():
            try:
                ep, turn, tool, phase = q.get(timeout=0.25)
                self.update(ep, turn, tool, phase)
            except Exception:
                continue


def auto_run_parallel(
    task: str,
    episodes: int,
    evolve_every: int,
    experiment: str | None = None,
    save_messages: bool = False,
    skills_dir: Path | None = None,
    snapshot_skills_dir: Path | None = None,
    max_turns: int = 50,
    parallel_episodes: int = 1,
    resume: bool = False,
    cognitive_config: CognitiveConfig | None = None,
):
    """Parallel-aware ``auto_run`` (used by SWE-Bench launchers).

    Runs whole evolve cycles in parallel batches with a live dashboard and a
    JSON checkpoint for resume. When ``parallel_episodes <= 1`` this still
    works but offers no concurrency benefit; prefer ``auto_run`` for the
    non-SWE-Bench launchers since it has stricter resume safety.
    """
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from evolve import EvolveEngine
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    cognitive_config = cognitive_config or CognitiveConfig.default()

    reflection_dir, evolution_log = _resolve_experiment_paths(experiment)

    ckpt_path = (EVOLVE_LOGS_DIR / experiment / "checkpoint.json") if experiment else None
    ckpt = _Checkpoint(ckpt_path) if resume and ckpt_path else _Checkpoint(None)

    recorder = None
    if experiment:
        from monitor.collector import ExperimentRecorder
        recorder = ExperimentRecorder(
            experiment_name=experiment,
            base_dir=MONITOR_DIR,
            config={
                "task": task,
                "episodes": episodes,
                "evolve_every": evolve_every,
                "model": os.getenv("MODEL_ID", "gpt-4o"),
                "max_turns": max_turns,
                "cognitive_config": cognitive_config.to_dict(),
            },
            save_messages=save_messages,
        )

    runtime_handler = resolve_runtime_task(task)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    loader = (
        SkillLoader(skills_dir=skills_dir, cognitive_config=cognitive_config)
        if skills_dir else None
    )
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=reflection_dir,
        max_turns=max_turns,
        cognitive_config=cognitive_config,
    )
    engine = EvolveEngine(
        skill_loader=agent.loader,
        reflection_dir=reflection_dir,
        evolution_log=evolution_log,
        k=evolve_every,
        cognitive_config=cognitive_config,
    )

    use_parallel = parallel_episodes > 1

    print(f"  Reflections → {reflection_dir}")
    print(f"  Evolution log → {evolution_log}")
    print(f"  Max turns per episode: {max_turns}")
    if use_parallel:
        print(f"  Parallel episodes per cycle: {parallel_episodes}")
    if ckpt.done_episodes:
        print(f"  Resuming: {len(ckpt.done_episodes)} episodes done, "
              f"last evolve cycle after ep {ckpt.last_evolve_cycle_ep}")

    if recorder:
        recorder.snapshot_skills("initial", agent.loader.skills, seq=0)
        recorder.snapshot_skill_files(agent.loader.skills_dir, "initial", seq=0)

    for ep in range(1, episodes + 1):
        is_cycle_start = ((ep - 1) % evolve_every == 0)
        cycle_end_ep = min(ep + evolve_every - 1, episodes)
        batch_eps = list(range(ep, cycle_end_ep + 1))

        if use_parallel and is_cycle_start and len(batch_eps) > 1:
            todo_eps = [e for e in batch_eps if e not in ckpt.done_episodes]
            cycle_num = (ep - 1) // evolve_every + 1
            last_ep = batch_eps[-1]

            if not todo_eps and last_ep <= ckpt.last_evolve_cycle_ep:
                continue

            if todo_eps:
                n = len(todo_eps)
                print(f"\n{'=' * 60}")
                print(f"Cycle {cycle_num} — episodes {todo_eps[0]}–{todo_eps[-1]} "
                      f"({n} workers)")
                print(f"{'=' * 60}")

                _manager = multiprocessing.Manager()
                status_queue = _manager.Queue()
                dashboard = _LiveDashboard(todo_eps)
                stop_event = threading.Event()
                display_thread = threading.Thread(
                    target=dashboard.drain_queue,
                    args=(status_queue, stop_event),
                    daemon=True,
                )
                display_thread.start()

                batch_start = time.time()
                futures_map: dict[Any, int] = {}
                with ProcessPoolExecutor(max_workers=min(parallel_episodes, n)) as pool:
                    for b_ep in todo_eps:
                        fut = pool.submit(
                            _run_episode_isolated,
                            task_name=task,
                            ep=b_ep,
                            skills_dir=skills_dir,
                            reflection_dir=reflection_dir,
                            max_turns=max_turns,
                            episode_counter_value=b_ep,
                            status_queue=status_queue,
                            cognitive_config=cognitive_config,
                        )
                        futures_map[fut] = b_ep

                    results_by_ep = _collect_futures_safe(
                        futures_map,
                        dashboard,
                        executor=pool,
                        episode_timeout=_episode_timeout_seconds() or None,
                    )

                stop_event.set()
                display_thread.join(timeout=1.0)
                dashboard.finalize()
                _cleanup_orphan_containers()

                batch_duration = time.time() - batch_start
                print(f"\n  Results:")
                for b_ep in todo_eps:
                    res = results_by_ep[b_ep]
                    dur = res["duration"]
                    tc = res.get("tool_calls", 0)
                    status = res.get("status_line") or ""
                    if "score=" in status:
                        status = status[status.rindex("score="):]
                    err_tag = " ⚠FAIL" if res.get("_error") else ""
                    print(f"    ep {b_ep:>3d}  {dur:>5.0f}s  {tc:>3d} calls  {status}{err_tag}")
                    if recorder and not res.get("_error"):
                        recorder.record_episode(b_ep, res["trace_dict"], res["reflection"], res["duration"])
                    ckpt.mark_done(b_ep)
                print(f"  Total: {n} episodes in {batch_duration:.0f}s")

            if last_ep % evolve_every == 0 and last_ep > ckpt.last_evolve_cycle_ep:
                print(f"\n--- Evolution (after ep {last_ep}) ---")
                cycle_start = time.time()
                test_kwargs: dict = {}
                if runtime_handler and runtime_handler.build_validation_tasks and runtime_handler.score_trace:
                    val_tasks = runtime_handler.build_validation_tasks(last_ep)
                    baseline_scores: list[float] = []
                    for t in val_tasks:
                        baseline_scores.append(float(runtime_handler.score_trace(agent.run(t))))
                    test_kwargs = {
                        "validation_tasks": val_tasks,
                        "baseline_scores": baseline_scores,
                        "score_fn": runtime_handler.score_trace,
                    }
                result = engine.cycle(**test_kwargs)
                cycle_duration = time.time() - cycle_start
                print(f"  Result: {result['result']} ({cycle_duration:.0f}s)")
                agent.reload()
                if recorder:
                    recorder.record_evolve_cycle(last_ep, result, cycle_duration)
                    recorder.snapshot_skills(f"after_cycle_{last_ep:03d}", agent.loader.skills, seq=last_ep)
                    recorder.snapshot_skill_files(
                        agent.loader.skills_dir, f"after_cycle_{last_ep:03d}", seq=last_ep
                    )
                ckpt.mark_evolve_cycle(last_ep)

            continue

        elif use_parallel and not is_cycle_start:
            continue

        # --- Sequential fallback inside auto_run_parallel (parallel disabled) ---
        if ep in ckpt.done_episodes:
            continue

        ep_start = time.time()
        episode_task = runtime_handler.build_episode_task(ep) if runtime_handler else task

        trace = agent.run(episode_task)
        if runtime_handler:
            outcome = runtime_handler.extract_outcome(trace)
            extra_evidence = (
                runtime_handler.build_evidence(trace)
                if runtime_handler.build_evidence else None
            )
            reflection = agent.reflect(trace, outcome=outcome, extra_evidence=extra_evidence)
            status_line = runtime_handler.format_episode_status(trace)
            if status_line:
                print(f"  {status_line}")
        else:
            reflection = agent.reflect(trace)
        ep_duration = time.time() - ep_start

        print(f"  Outcome: {reflection.get('outcome', '?')}")

        if recorder:
            recorder.record_episode(ep, trace.to_dict(), reflection, ep_duration)
        ckpt.mark_done(ep)

        if ep % evolve_every == 0 and ep > ckpt.last_evolve_cycle_ep:
            print(f"\n--- Evolution Cycle (after episode {ep}) ---")
            cycle_start = time.time()
            test_kwargs = {}
            if runtime_handler and runtime_handler.build_validation_tasks and runtime_handler.score_trace:
                val_tasks = runtime_handler.build_validation_tasks(ep)
                baseline_scores: list[float] = []
                for t in val_tasks:
                    baseline_scores.append(float(runtime_handler.score_trace(agent.run(t))))
                test_kwargs = {
                    "validation_tasks": val_tasks,
                    "baseline_scores": baseline_scores,
                    "score_fn": runtime_handler.score_trace,
                }

            result = engine.cycle(**test_kwargs)
            cycle_duration = time.time() - cycle_start

            print(f"  Result: {result['result']}")
            agent.reload()

            if recorder:
                recorder.record_evolve_cycle(ep, result, cycle_duration)
                recorder.snapshot_skills(f"after_cycle_{ep:03d}", agent.loader.skills, seq=ep)
                recorder.snapshot_skill_files(
                    agent.loader.skills_dir, f"after_cycle_{ep:03d}", seq=ep
                )
            ckpt.mark_evolve_cycle(ep)

    if recorder:
        recorder.finalize()

    if snapshot_skills_dir is not None:
        snapshot_skills_dir.parent.mkdir(parents=True, exist_ok=True)
        if snapshot_skills_dir.exists():
            shutil.rmtree(snapshot_skills_dir)
        shutil.copytree(agent.loader.skills_dir, snapshot_skills_dir)
        print(f"Skills snapshot → {snapshot_skills_dir}")

    print(f"\n{'=' * 60}")
    print(f"Done. {episodes} episodes. Skills: {list(agent.loader.skills.keys())}")
    if recorder:
        print(f"Monitor logs → {recorder.run_dir}")


def eval_run_parallel(
    task: str,
    episodes: int,
    experiment: str | None = None,
    skills_dir: Path | None = None,
    max_turns: int = 50,
    parallel_episodes: int = 1,
    resume: bool = False,
    cognitive_config: CognitiveConfig | None = None,
):
    """Parallel-aware evaluation (used by SWE-Bench eval scripts).

    Adds: live dashboard for batches, ``eval_summary.json`` aggregate file,
    crash isolation per worker, and JSON checkpoint resume. Falls back to
    serial inside the same loop when ``parallel_episodes <= 1``.
    """
    from environment.tasks import resolve_runtime_task

    cognitive_config = cognitive_config or CognitiveConfig.default()
    use_parallel = parallel_episodes > 1
    runtime_handler = resolve_runtime_task(task)

    ckpt_path = MONITOR_DIR / experiment / "checkpoint.json" if experiment else None
    ckpt = _Checkpoint(ckpt_path) if resume and ckpt_path else _Checkpoint(None)

    recorder = None
    if experiment:
        from monitor.collector import ExperimentRecorder
        recorder = ExperimentRecorder(
            experiment_name=experiment,
            base_dir=MONITOR_DIR,
            config={
                "task": task,
                "mode": "eval",
                "episodes": episodes,
                "model": os.getenv("MODEL_ID", "gpt-4o"),
                "max_turns": max_turns,
                "parallel_episodes": parallel_episodes,
                "cognitive_config": cognitive_config.to_dict(),
            },
        )

    print(f"  Mode: evaluation only (no reflection, no evolution)")
    print(f"  Episodes: {episodes}")
    print(f"  Skills dir: {skills_dir or '(default)'}")
    print(f"  Max turns: {max_turns}")
    if use_parallel:
        print(f"  Parallel workers: {parallel_episodes}")
    if ckpt.done_episodes:
        print(f"  Resuming: {len(ckpt.done_episodes)} episodes already done, skipping them.")

    all_results: list[dict] = []
    batch_size = parallel_episodes if use_parallel else 1
    total_start = time.time()

    for batch_start_ep in range(1, episodes + 1, batch_size):
        batch_eps = list(range(batch_start_ep, min(batch_start_ep + batch_size, episodes + 1)))
        todo_eps = [ep for ep in batch_eps if ep not in ckpt.done_episodes]
        if not todo_eps:
            continue
        n = len(todo_eps)

        if use_parallel and n > 1:
            print(f"\n{'=' * 60}")
            print(f"Eval batch — episodes {todo_eps[0]}–{todo_eps[-1]} ({n} workers)")
            print(f"{'=' * 60}")

            _manager = multiprocessing.Manager()
            status_queue = _manager.Queue()
            dashboard = _LiveDashboard(todo_eps)
            stop_event = threading.Event()
            display_thread = threading.Thread(
                target=dashboard.drain_queue,
                args=(status_queue, stop_event),
                daemon=True,
            )
            display_thread.start()

            b_start = time.time()
            futures_map: dict[Any, int] = {}
            with ProcessPoolExecutor(max_workers=min(parallel_episodes, n)) as pool:
                for b_ep in todo_eps:
                    fut = pool.submit(
                        _run_episode_eval_only,
                        task_name=task,
                        ep=b_ep,
                        skills_dir=skills_dir,
                        max_turns=max_turns,
                        status_queue=status_queue,
                        cognitive_config=cognitive_config,
                    )
                    futures_map[fut] = b_ep

                results_by_ep = _collect_futures_safe(
                    futures_map,
                    dashboard,
                    executor=pool,
                    episode_timeout=_episode_timeout_seconds() or None,
                )

            stop_event.set()
            display_thread.join(timeout=1.0)
            dashboard.finalize()
            _cleanup_orphan_containers()

            b_duration = time.time() - b_start
            print(f"\n  Results:")
            for b_ep in todo_eps:
                res = results_by_ep[b_ep]
                all_results.append(res)
                score = res["outcome"]
                tc = res["tool_calls"]
                dur = res["duration"]
                status = res.get("status_line") or ""
                if "score=" in status:
                    status = status[status.rindex("score="):]
                err_tag = " ⚠FAIL" if res.get("_error") else ""
                print(f"    ep {b_ep:>3d}  {dur:>5.0f}s  {tc:>3d} calls  score={score:.1f}  {status}{err_tag}")
                if recorder and not res.get("_error"):
                    recorder.record_episode(b_ep, res["trace_dict"], None, res["duration"])
                ckpt.mark_done(b_ep)
            print(f"  Batch: {n} episodes in {b_duration:.0f}s")

        else:
            for b_ep in todo_eps:
                print(f"\n{'=' * 60}")
                print(f"Eval episode {b_ep}/{episodes}")
                print(f"{'=' * 60}")

                try:
                    res = _run_episode_eval_only(
                        task_name=task,
                        ep=b_ep,
                        skills_dir=skills_dir,
                        max_turns=max_turns,
                        cognitive_config=cognitive_config,
                    )
                except Exception as exc:
                    err_msg = str(exc).split("\n")[0][:120]
                    print(f"  ⚠ Episode {b_ep} FAILED: {err_msg}")
                    res = {"ep": b_ep, "outcome": 0.0, "duration": 0.0, "tool_calls": 0,
                           "status_line": f"FAILED: {err_msg}", "last_tool": "-",
                           "trace_dict": {"task": "", "skills_loaded": [], "tool_calls_log": [],
                                          "final_response": f"Worker crashed: {err_msg}"},
                           "_error": True}

                all_results.append(res)
                score = res["outcome"]
                tc = res["tool_calls"]
                dur = res["duration"]
                status = res.get("status_line") or ""
                print(f"  {dur:.0f}s  {tc} calls  score={score:.1f}  {status}")
                if recorder and not res.get("_error"):
                    recorder.record_episode(b_ep, res["trace_dict"], None, res["duration"])
                ckpt.mark_done(b_ep)

    if recorder:
        recorder.finalize()

    total_duration = time.time() - total_start
    scores = [r["outcome"] for r in all_results]
    resolved = sum(1 for s in scores if s >= 1.0)
    has_patch = sum(1 for s in scores if 0.0 < s < 1.0)
    no_patch = sum(1 for s in scores if s == 0.0)
    avg_score = sum(scores) / len(scores) if scores else 0.0

    summary_path = None
    if experiment:
        summary = {
            "experiment": experiment,
            "mode": "eval",
            "episodes": len(scores),
            "resolved": resolved,
            "has_patch_only": has_patch,
            "no_patch": no_patch,
            "avg_score": round(avg_score, 4),
            "total_duration_sec": round(total_duration, 1),
            "per_episode": [
                {
                    "ep": r["ep"],
                    "outcome": r["outcome"],
                    "duration": round(r["duration"], 1),
                    "tool_calls": r["tool_calls"],
                    "status_line": r.get("status_line"),
                }
                for r in all_results
            ],
        }
        summary_path = MONITOR_DIR / experiment / "eval_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(_json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\n{'=' * 60}")
    print(f"  EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Total episodes    : {len(scores)}")
    print(f"  Resolved  (1.0)   : {resolved}  ({resolved/len(scores)*100:.0f}%)" if scores else "")
    print(f"  Patch only (0.1)  : {has_patch}")
    print(f"  No patch  (0.0)   : {no_patch}")
    print(f"  Avg score         : {avg_score:.3f}")
    print(f"  Wall time         : {total_duration:.0f}s")
    if summary_path:
        print(f"  Summary           : {summary_path}")
    if recorder:
        print(f"  Logs              : {recorder.run_dir}")
    print(f"{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(description="Self-Evolving Agent — Skill is All You Need")
    parser.add_argument("--task", type=str, default=None, help="Task string")
    parser.add_argument("--evolve", action="store_true", help="Enable evolution")
    parser.add_argument("--eval", action="store_true",
                        help="Run frozen-skill evaluation without reflection or evolution")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--evolve-every", type=int, default=5)
    parser.add_argument("-e", "--experiment", type=str, default=None,
                        help="Experiment name (enables monitoring; isolates reflections)")
    parser.add_argument("--save-messages", action="store_true",
                        help="Persist full message history per episode")
    parser.add_argument("--max-turns", type=int, default=50,
                        help="Max tool-call turns per episode (default: 50)")
    parser.add_argument("--skills-dir", type=str, default=None,
                        help="Load skills from this directory (useful for frozen eval).")
    parser.add_argument("--snapshot-skills-dir", type=str, default=None,
                        help="Copy the final skills directory to this path after the run.")
    parser.add_argument("--parallel-episodes", type=int, default=1,
                        help="Run this many episodes concurrently inside each evolve cycle "
                             "(or each eval batch). Default: 1 (sequential, original "
                             "behaviour). Values > 1 enable the SWE-Bench-oriented parallel "
                             "path with a live dashboard, JSON checkpoint, and orphan "
                             "container cleanup.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue an existing experiment from the episode after the "
                             "last saved reflection (sequential mode), or from a "
                             "checkpoint.json (when --parallel-episodes > 1).")
    parser.add_argument("--cognitive-mode", type=str, default=MODE_FULL_SWDV,
                        choices=list(ALLOWED_MODES),
                        help="Cognitive ablation mode (default: %(default)s — "
                             "full SWDV with soul + cognitive prompt + SWDV "
                             "reflection + skill phase tags).")
    parser.add_argument("--enabled-organs", type=str, default=",".join(SWDV_ORGANS),
                        help="Comma-separated SWDV organs to enable when "
                             "--cognitive-mode=swdv_partial. Allowed: "
                             "sense,world_model,decide,value. Ignored in other modes.")
    args = parser.parse_args()

    cognitive_config = _build_cognitive_config(args.cognitive_mode, args.enabled_organs)
    if not cognitive_config.is_default:
        print(f"  Cognitive ablation: {cognitive_config.to_dict()}")

    global _SKILLS_DIR
    _SKILLS_DIR = Path(args.skills_dir).expanduser().resolve() if args.skills_dir else None
    snapshot_dir = Path(args.snapshot_skills_dir).expanduser().resolve() if args.snapshot_skills_dir else None
    use_parallel = args.parallel_episodes > 1

    if args.eval:
        if use_parallel:
            eval_run_parallel(
                args.task or "Solve the given problem.",
                args.episodes,
                experiment=args.experiment,
                skills_dir=_SKILLS_DIR,
                max_turns=args.max_turns,
                parallel_episodes=args.parallel_episodes,
                resume=args.resume,
                cognitive_config=cognitive_config,
            )
        else:
            eval_run(
                args.task or "Solve the given problem.",
                args.episodes,
                experiment=args.experiment,
                skills_dir=_SKILLS_DIR,
                max_turns=args.max_turns,
                cognitive_config=cognitive_config,
            )
    elif args.evolve:
        if use_parallel:
            auto_run_parallel(
                args.task or "Solve the given problem.",
                args.episodes,
                args.evolve_every,
                experiment=args.experiment,
                save_messages=args.save_messages,
                skills_dir=_SKILLS_DIR,
                snapshot_skills_dir=snapshot_dir,
                max_turns=args.max_turns,
                parallel_episodes=args.parallel_episodes,
                resume=args.resume,
                cognitive_config=cognitive_config,
            )
        else:
            auto_run(
                args.task or "Solve the given problem.",
                args.episodes,
                args.evolve_every,
                experiment=args.experiment,
                save_messages=args.save_messages,
                skills_dir=_SKILLS_DIR,
                snapshot_skills_dir=snapshot_dir,
                max_turns=args.max_turns,
                resume=args.resume,
                cognitive_config=cognitive_config,
            )
    elif args.task:
        single_episode(
            args.task,
            max_turns=args.max_turns,
            cognitive_config=cognitive_config,
        )
    else:
        repl(cognitive_config=cognitive_config)


_SKILLS_DIR: Path | None = None


if __name__ == "__main__":
    main()
