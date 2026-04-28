#!/usr/bin/env python3
"""
swe_main.py — SWE-Bench–oriented entry for the Self-Evolving Agent.

Adds parallel episode batches, evaluation-only mode, and SWE-Bench Docker
cleanup on top of the generic ``main.py`` loop. Use this from
``example/run_swebench_*.sh`` so ``main.py`` stays easy to merge with upstream.

Modes:
    python swe_main.py                          # interactive REPL
    python swe_main.py --task "do something"    # single episode
    python swe_main.py --evolve --episodes 20   # auto-run with evolution
    python swe_main.py --eval --task swebench   # eval-only (frozen skills)
"""
from __future__ import annotations

import argparse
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

load_dotenv(override=True)

import json as _json
import traceback as _traceback

PROJECT_ROOT = Path(__file__).resolve().parent
EVOLVE_LOGS_DIR = PROJECT_ROOT / "evolve" / "logs"
MONITOR_DIR = PROJECT_ROOT / "monitor" / "raw_logs"


# ---------------------------------------------------------------------------
# Checkpoint: tracks which episodes are done so runs can resume after crashes.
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


def _resolve_experiment_paths(experiment: str | None) -> tuple[Path, Path]:
    """Return (reflection_dir, evolution_log) isolated per experiment."""
    if experiment:
        base = EVOLVE_LOGS_DIR / experiment
        return base / "reflections", base / "evolution_log.md"
    return EVOLVE_LOGS_DIR / "reflections", EVOLVE_LOGS_DIR / "evolution_log.md"


def repl():
    from agent import AgentLoop
    agent = AgentLoop()
    print(f"Model: {os.getenv('MODEL_ID', 'gpt-4o')}")
    print(f"Skills: {len(agent.loader.skills)} ({', '.join(agent.loader.skills) or 'none'})")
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


def single_episode(task: str, max_turns: int = 50):
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    runtime_handler = resolve_runtime_task(task)
    episode_task = runtime_handler.build_episode_task(1) if runtime_handler else task

    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    agent = AgentLoop(
        skill_loader=SkillLoader(skills_dir=_SKILLS_DIR) if _SKILLS_DIR else None,
        environment_runtime=env_rt,
        max_turns=max_turns,
    )
    trace = agent.run(episode_task)
    print(f"\n--- Final Response ---\n{trace.final_response}")


def _run_episode_isolated(
    task_name: str,
    ep: int,
    skills_dir: Path | None,
    reflection_dir: Path,
    max_turns: int,
    episode_counter_value: int,
    status_queue: Any = None,
) -> dict[str, Any]:
    """Run a single episode in an isolated process.

    Creates a fresh AgentLoop / EnvironmentRuntime / registry so no mutable
    state is shared with the parent or sibling workers.  Returns a plain dict
    with everything the caller needs to record + reflect.

    If *status_queue* is provided (a ``Manager().Queue()``), pushes
    ``(ep, turn, tool_name, phase)`` tuples for the live dashboard.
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
    loader = SkillLoader(skills_dir=skills_dir) if skills_dir else None
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=reflection_dir,
        max_turns=max_turns,
        verbose=False,
        on_tool_call=_on_tool_call,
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
) -> dict[str, Any]:
    """Run a single episode for evaluation only (no reflection, no file writes).

    Like ``_run_episode_isolated`` but skips reflection and does not need
    a reflection_dir.  Returns outcome, status, and trace summary.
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
    loader = SkillLoader(skills_dir=skills_dir) if skills_dir else None
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=None,
        max_turns=max_turns,
        verbose=False,
        on_tool_call=_on_tool_call,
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
    """Kill any leftover agent-evolve-swebench Docker containers.

    Runs after each parallel batch as a safety net — if a worker process died
    without calling ``DockerSession.cleanup()``, its container would keep
    running and consuming memory until ``sleep 2h`` expires.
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


def _collect_futures_safe(
    futures_map: dict[Any, int],
    dashboard: "_LiveDashboard | None" = None,
) -> dict[int, dict]:
    """Collect results from futures, handling per-worker exceptions gracefully."""
    results: dict[int, dict] = {}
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
            results[b_ep] = {
                "ep": b_ep,
                "outcome": 0.0,
                "duration": 0.0,
                "status_line": f"FAILED: {err_msg}",
                "tool_calls": 0,
                "last_tool": "-",
                "trace_dict": {"task": "", "skills_loaded": [], "tool_calls_log": [],
                               "final_response": f"Worker crashed: {err_msg}"},
                "reflection": None,
                "_error": True,
            }
    return results


class _LiveDashboard:
    """Renders a live multi-line status table for parallel workers.

    Each worker row shows: ep number, phase, turn count, last tool name.
    The table is redrawn in-place using ANSI escape sequences.
    Falls back to simple line-by-line output if the terminal doesn't
    support ANSI (e.g. piped to file).
    """

    def __init__(self, episodes: list[int]):
        self._eps = episodes
        self._lock = threading.Lock()
        self._use_ansi = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        # per-episode state: {ep: (turn, last_tool, phase, elapsed)}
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
        # Move cursor up to overwrite previous table
        if self._lines_printed > 0:
            sys.stdout.write(f"\033[{self._lines_printed}F")

        lines: list[str] = []
        for ep in self._eps:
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
            lines.append(line)

        done_count = sum(1 for _, _, p, _ in self._state.values() if p == "done")
        lines.append(f"  {'─' * 50}  [{done_count}/{len(self._eps)} done]")

        output = "\n".join(lines) + "\n"
        sys.stdout.write(output)
        sys.stdout.flush()
        self._lines_printed = len(lines)

    def finalize(self) -> None:
        """Print final state and stop overwriting."""
        with self._lock:
            if self._use_ansi and self._lines_printed > 0:
                # Overwrite one last time with final state
                self._render()
            self._lines_printed = 0

    def drain_queue(
        self,
        q: multiprocessing.Queue,
        stop_event: threading.Event,
    ) -> None:
        """Consumer loop — run in a daemon thread."""
        while not stop_event.is_set():
            try:
                ep, turn, tool, phase = q.get(timeout=0.25)
                self.update(ep, turn, tool, phase)
            except Exception:
                continue


def auto_run(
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
):
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from evolve import EvolveEngine
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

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
            },
            save_messages=save_messages,
        )

    runtime_handler = resolve_runtime_task(task)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    loader = SkillLoader(skills_dir=skills_dir) if skills_dir else None
    agent = AgentLoop(
        skill_loader=loader,
        environment_runtime=env_rt,
        reflection_dir=reflection_dir,
        max_turns=max_turns,
    )
    engine = EvolveEngine(
        skill_loader=agent.loader,
        reflection_dir=reflection_dir,
        evolution_log=evolution_log,
        k=evolve_every,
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
            # --- Parallel path with live dashboard ---
            todo_eps = [e for e in batch_eps if e not in ckpt.done_episodes]
            cycle_num = (ep - 1) // evolve_every + 1
            last_ep = batch_eps[-1]

            # Skip entire cycle if all episodes + evolve already done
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
                        )
                        futures_map[fut] = b_ep

                    results_by_ep = _collect_futures_safe(futures_map, dashboard)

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

            # Evolve (skip if already done in a previous run)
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

        # --- Sequential path (default, unchanged logic) ---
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


def eval_run(
    task: str,
    episodes: int,
    experiment: str | None = None,
    skills_dir: Path | None = None,
    max_turns: int = 50,
    parallel_episodes: int = 1,
    resume: bool = False,
):
    """Evaluation-only run: execute episodes with frozen skills, no reflection or evolution.

    Each episode runs the agent, evaluates the result via the harness, and
    records the outcome.  Skills are never modified.
    """
    from environment.tasks import resolve_runtime_task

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
        # Filter out already-done episodes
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
                    )
                    futures_map[fut] = b_ep

                results_by_ep = _collect_futures_safe(futures_map, dashboard)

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

    # ── Summary ──────────────────────────────────────────────────────────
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
                        help="Evaluation-only mode: run episodes with frozen skills, "
                             "no reflection or evolution. Reports aggregate scores.")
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
                        help="Run this many episodes in parallel within each evolve cycle. "
                             "Default: 1 (sequential, original behavior).")
    parser.add_argument("--resume", action="store_true",
                        help="Resume a previous run: skip already-completed episodes "
                             "(requires --experiment to identify the run).")
    args = parser.parse_args()

    global _SKILLS_DIR
    _SKILLS_DIR = Path(args.skills_dir).expanduser().resolve() if args.skills_dir else None
    snapshot_dir = Path(args.snapshot_skills_dir).expanduser().resolve() if args.snapshot_skills_dir else None

    if args.eval:
        eval_run(
            args.task or "swebench",
            args.episodes,
            experiment=args.experiment,
            skills_dir=_SKILLS_DIR,
            max_turns=args.max_turns,
            parallel_episodes=args.parallel_episodes,
            resume=args.resume,
        )
    elif args.evolve:
        auto_run(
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
        )
    elif args.task:
        single_episode(args.task, max_turns=args.max_turns)
    else:
        repl()


_SKILLS_DIR: Path | None = None


if __name__ == "__main__":
    main()
