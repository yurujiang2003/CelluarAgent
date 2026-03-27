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
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parent
REFLECTION_DIR = PROJECT_ROOT / "evolve" / "logs" / "reflections"
EVOLUTION_LOG = PROJECT_ROOT / "evolve" / "logs" / "evolution_log.md"
MONITOR_DIR = PROJECT_ROOT / "monitor" / "raw_logs"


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


def single_episode(task: str):
    from agent import AgentLoop
    agent = AgentLoop()
    trace = agent.run(task)
    print(f"\n--- Final Response ---\n{trace.final_response}")


def auto_run(
    task: str,
    episodes: int,
    evolve_every: int,
    experiment: str | None = None,
    save_messages: bool = False,
):
    from agent import AgentLoop
    from evolve import EvolveEngine
    from environment.tasks import resolve_runtime_task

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
            },
            save_messages=save_messages,
        )

    agent = AgentLoop(reflection_dir=REFLECTION_DIR)
    engine = EvolveEngine(
        skill_loader=agent.loader,
        reflection_dir=REFLECTION_DIR,
        evolution_log=EVOLUTION_LOG,
        k=evolve_every,
    )

    if recorder:
        recorder.snapshot_skills("initial", agent.loader.skills, seq=0)

    runtime_handler = resolve_runtime_task(task)

    for ep in range(1, episodes + 1):
        print(f"\n{'=' * 60}\nEpisode {ep}/{episodes}\n{'=' * 60}")

        ep_start = time.time()
        episode_task = runtime_handler.build_episode_task(ep) if runtime_handler else task

        trace = agent.run(episode_task)
        if runtime_handler:
            outcome = runtime_handler.extract_outcome(trace)
            reflection = agent.reflect(trace, outcome=outcome)
            status_line = runtime_handler.format_episode_status(trace)
            if status_line:
                print(f"  {status_line}")
        else:
            reflection = agent.reflect(trace)
        ep_duration = time.time() - ep_start

        print(f"  Outcome: {reflection.get('outcome', '?')}")

        if recorder:
            recorder.record_episode(ep, trace.to_dict(), reflection, ep_duration)

        if ep % evolve_every == 0:
            print(f"\n--- Evolution Cycle (after episode {ep}) ---")
            cycle_start = time.time()
            result = engine.cycle()
            cycle_duration = time.time() - cycle_start

            print(f"  Result: {result['result']}")
            agent.reload()

            if recorder:
                recorder.record_evolve_cycle(ep, result, cycle_duration)
                recorder.snapshot_skills(f"after_cycle_{ep:03d}", agent.loader.skills, seq=ep)

    if recorder:
        recorder.finalize()

    print(f"\n{'=' * 60}")
    print(f"Done. {episodes} episodes. Skills: {list(agent.loader.skills.keys())}")
    if recorder:
        print(f"Monitor logs → {recorder.run_dir}")


def main():
    parser = argparse.ArgumentParser(description="Self-Evolving Agent — Skill is All You Need")
    parser.add_argument("--task", type=str, default=None, help="Task string")
    parser.add_argument("--evolve", action="store_true", help="Enable evolution")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--evolve-every", type=int, default=5)
    parser.add_argument("-e", "--experiment", type=str, default=None,
                        help="Experiment name (enables monitoring)")
    parser.add_argument("--save-messages", action="store_true",
                        help="Persist full message history per episode")
    args = parser.parse_args()

    if args.evolve:
        auto_run(
            args.task or "Solve the given problem.",
            args.episodes,
            args.evolve_every,
            experiment=args.experiment,
            save_messages=args.save_messages,
        )
    elif args.task:
        single_episode(args.task)
    else:
        repl()


if __name__ == "__main__":
    main()
