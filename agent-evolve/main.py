#!/usr/bin/env python3
"""
main.py — Single entry point for the Self-Evolving Agent.

Modes:
    python main.py                          # interactive REPL
    python main.py --task "do something"    # single episode
    python main.py --evolve --episodes 20   # auto-run with evolution
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parent
EVOLVE_LOGS_DIR = PROJECT_ROOT / "evolve" / "logs"
MONITOR_DIR = PROJECT_ROOT / "monitor" / "raw_logs"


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


def eval_run(
    task: str,
    episodes: int,
    experiment: str | None = None,
    skills_dir: Path | None = None,
    max_turns: int = 50,
):
    """Run frozen-skill evaluation: no reflection, no evolution, no skill writes."""
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

    runtime_handler = resolve_runtime_task(task)
    env_rt = EnvironmentRuntime(active_task=runtime_handler.name if runtime_handler else None)
    agent = AgentLoop(
        skill_loader=SkillLoader(skills_dir=skills_dir) if skills_dir else None,
        environment_runtime=env_rt,
        max_turns=max_turns,
        preload_skill_layer="learned" if skills_dir else None,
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
):
    from agent import AgentLoop
    from agent.skills import SkillLoader
    from evolve import EvolveEngine
    from environment.tasks import resolve_runtime_task
    from environment import EnvironmentRuntime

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
    parser.add_argument("--resume", action="store_true",
                        help="Continue an existing experiment from the episode after the "
                             "last saved reflection. Errors if the experiment has no "
                             "prior reflections or --episodes is not past what's saved.")
    args = parser.parse_args()

    global _SKILLS_DIR
    _SKILLS_DIR = Path(args.skills_dir).expanduser().resolve() if args.skills_dir else None
    snapshot_dir = Path(args.snapshot_skills_dir).expanduser().resolve() if args.snapshot_skills_dir else None

    if args.eval:
        eval_run(
            args.task or "Solve the given problem.",
            args.episodes,
            experiment=args.experiment,
            skills_dir=_SKILLS_DIR,
            max_turns=args.max_turns,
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
            resume=args.resume,
        )
    elif args.task:
        single_episode(args.task, max_turns=args.max_turns)
    else:
        repl()


_SKILLS_DIR: Path | None = None


if __name__ == "__main__":
    main()
