#!/usr/bin/env python3
"""End-to-end evolve example.

Runs the full loop:
1) episode execution
2) value reflection
3) propose/apply/test (every N episodes)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agent import AgentLoop
from evolve import EvolveEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFLECTION_DIR = PROJECT_ROOT / "evolve" / "logs" / "reflections"
EVOLUTION_LOG = PROJECT_ROOT / "evolve" / "logs" / "evolution_log.md"


def default_score_fn(trace) -> float:
    """Lightweight local score fallback for example testing.

    This is intentionally simple for an example script:
    - 1.0 if final response contains 'success'
    - 0.0 otherwise
    """
    return 1.0 if "success" in (trace.final_response or "").lower() else 0.0


def run_full_evolve(
    task: str,
    episodes: int,
    evolve_every: int,
    validation_tasks: list[str],
) -> None:
    agent = AgentLoop(reflection_dir=REFLECTION_DIR)
    engine = EvolveEngine(
        skill_loader=agent.loader,
        reflection_dir=REFLECTION_DIR,
        evolution_log=EVOLUTION_LOG,
        k=evolve_every,
    )

    print(f"Project: {PROJECT_ROOT}")
    print(f"Reflections: {REFLECTION_DIR}")
    print(f"Evolution log: {EVOLUTION_LOG}")
    print(f"Episodes: {episodes}, evolve_every: {evolve_every}")
    print(f"Validation tasks: {len(validation_tasks)}")

    baseline_scores = [0.0 for _ in validation_tasks] if validation_tasks else None

    for ep in range(1, episodes + 1):
        print(f"\n{'=' * 72}")
        print(f"Episode {ep}/{episodes}")
        print(f"{'=' * 72}")

        trace = agent.run(task)
        reflection = agent.reflect(trace)

        outcome = reflection.get("outcome", {})
        if isinstance(outcome, dict):
            print(
                "Reflection outcome: "
                f"success={outcome.get('success')} "
                f"score={outcome.get('score')} "
                f"source={outcome.get('source')}"
            )
        else:
            print(f"Reflection outcome: {outcome}")

        if ep % evolve_every != 0:
            continue

        print(f"\n--- Evolution cycle (after episode {ep}) ---")
        result = engine.cycle(
            validation_tasks=validation_tasks,
            baseline_scores=baseline_scores,
            score_fn=default_score_fn,
        )
        print(f"Cycle result: {result.get('result')}")
        proposal = result.get("proposal")
        if proposal:
            print(
                "Proposal: "
                f"{proposal.get('action')} {proposal.get('skill_name')} "
                f"[{proposal.get('phase')}]"
            )

        # Refresh skills into runtime after each cycle.
        agent.reload()

    print(f"\n{'=' * 72}")
    print("Full evolve run completed.")
    print(f"Current skills: {list(agent.loader.skills.keys())}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full end-to-end evolve loop.")
    parser.add_argument(
        "--task",
        type=str,
        default="Solve the given problem.",
        help="Main episode task.",
    )
    parser.add_argument("--episodes", type=int, default=6, help="Total episodes to run.")
    parser.add_argument(
        "--evolve-every",
        type=int,
        default=3,
        help="Run one evolve cycle every N episodes.",
    )
    parser.add_argument(
        "--validation-task",
        action="append",
        default=[],
        help="Validation task (repeat flag for multiple tasks).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_full_evolve(
        task=args.task,
        episodes=args.episodes,
        evolve_every=args.evolve_every,
        validation_tasks=args.validation_task,
    )


if __name__ == "__main__":
    main()

