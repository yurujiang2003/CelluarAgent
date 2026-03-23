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
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parent
REFLECTION_DIR = PROJECT_ROOT / "evolve" / "logs" / "reflections"
EVOLUTION_LOG = PROJECT_ROOT / "evolve" / "logs" / "evolution_log.md"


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


def auto_run(task: str, episodes: int, evolve_every: int):
    from agent import AgentLoop
    from evolve import EvolveEngine

    agent = AgentLoop(reflection_dir=REFLECTION_DIR)
    engine = EvolveEngine(
        skill_loader=agent.loader,
        reflection_dir=REFLECTION_DIR,
        evolution_log=EVOLUTION_LOG,
        k=evolve_every,
    )

    for ep in range(1, episodes + 1):
        print(f"\n{'=' * 60}\nEpisode {ep}/{episodes}\n{'=' * 60}")

        trace = agent.run(task)
        reflection = agent.reflect(trace)
        print(f"  Outcome: {reflection.get('outcome', '?')}")

        if ep % evolve_every == 0:
            print(f"\n--- Evolution Cycle (after episode {ep}) ---")
            result = engine.cycle()
            print(f"  Result: {result['result']}")
            agent.reload()

    print(f"\n{'=' * 60}")
    print(f"Done. {episodes} episodes. Skills: {list(agent.loader.skills.keys())}")


def main():
    parser = argparse.ArgumentParser(description="Self-Evolving Agent — Skill is All You Need")
    parser.add_argument("--task", type=str, default=None, help="Task string")
    parser.add_argument("--evolve", action="store_true", help="Enable evolution")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--evolve-every", type=int, default=5)
    args = parser.parse_args()

    if args.evolve:
        auto_run(args.task or "Solve the given problem.", args.episodes, args.evolve_every)
    elif args.task:
        single_episode(args.task)
    else:
        repl()


if __name__ == "__main__":
    main()
