"""Run reproducible CorpDesk SWDV ablations with skill evolution."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import pickle
import shutil
from pathlib import Path
from typing import Any

from cwb.agentlab.agents.minimal_agent import DEFAULT_MODEL_KEY
from cwb.agentlab.agents.ovoskill_agent import (
    _add_pythonpath,
    _model_id_from_key,
    _resolve_celluar_agent_root,
    _resolve_cognitive_config,
    configure_openrouter_environment,
)
from cwb.agentlab.run_smoke import _check_server, _require_openrouter_if_needed
from cwb.agentlab.run_task_pack import (
    build_pack_study,
    patch_agentlab_error_report,
    select_pack_task_ids,
    slice_task_ids,
)


LOGGER = logging.getLogger(__name__)
SWDV_ORGANS = ("sense", "world_model", "decide", "value")
ABLATIONS = (
    "swdv",
    "no_sense",
    "no_world_model",
    "no_decide",
    "no_value",
    "no_swdv",
)


class _ReflectionOnlyEnvironmentRuntime:
    """Minimal runtime for AgentLoop instances used only for reflection."""

    tool_defs: list[dict[str, Any]] = []

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        return f"Error: reflection-only runtime cannot dispatch {name!r}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one CorpDesk SWDV ablation and evolve learned skills every k tasks."
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:5000")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=100)
    parser.add_argument("--evolve-every", type=int, default=5)
    parser.add_argument("--ablation", choices=ABLATIONS, default="no_sense")
    parser.add_argument("--task-retries", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--max-tool-turns", type=int, default=10)
    parser.add_argument("--avg-step-timeout", type=int, default=180)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--experiment", default=None)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Continue an existing experiment, skipping recorded episodes and cycles.",
    )
    parser.add_argument("--celluar-agent-root", default=None)
    parser.add_argument("--skills-dir", default=None)
    parser.add_argument(
        "--monitor-root",
        default=None,
        help="Directory for reflections, evolution logs, and skill snapshots.",
    )
    parser.add_argument(
        "--exp-root",
        default=os.environ.get("AGENTLAB_EXP_ROOT", str(Path.home() / "agentlab_results")),
    )
    return parser.parse_args()


def _safe_name(value: str) -> str:
    return (
        value.replace("/", "-")
        .replace(":", "-")
        .replace(" ", "-")
        .replace("_", "-")
        .lower()
    )


def resolve_ablation(ablation: str, root: Path):
    """Return cognitive mode, enabled organs, and the resolved config."""

    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}; expected one of {ABLATIONS}")
    if ablation == "swdv":
        mode = "swdv"
        organs = SWDV_ORGANS
    elif ablation == "no_swdv":
        mode = "no_swdv"
        organs = ()
    else:
        mode = "swdv_partial"
        disabled = ablation.removeprefix("no_")
        organs = tuple(organ for organ in SWDV_ORGANS if organ != disabled)
    enabled_organs = ",".join(organs)
    return mode, organs, _resolve_cognitive_config(mode, enabled_organs, root)


def _copy_initial_skills(source: Path, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(
            f"Skills work directory already exists: {dest}. "
            "Use a new --experiment or remove the directory explicitly."
        )
    shutil.copytree(source, dest)


def _recorded_episode_ids(run_dir: Path) -> set[int]:
    episode_ids: set[int] = set()
    for path in (run_dir / "episodes").glob("episode_*.json"):
        try:
            episode_ids.add(int(path.stem.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            continue
    return episode_ids


def _recorded_evolution_episodes(run_dir: Path) -> set[int]:
    after_episodes: set[int] = set()
    for path in (run_dir / "evolve_cycles").glob("cycle_*.json"):
        data = _read_json(path)
        try:
            after_episodes.add(int(data["after_episode"]))
        except (KeyError, TypeError, ValueError):
            continue
    return after_episodes


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_step_infos(exp_dir: Path) -> list[Any]:
    paths = sorted(
        exp_dir.glob("step_*.pkl.gz"),
        key=lambda path: int(path.stem.split("_", 1)[1].split(".", 1)[0]),
    )
    steps = []
    for path in paths:
        with gzip.open(path, "rb") as handle:
            steps.append(pickle.load(handle))
    return steps


def _extract_tool_calls_from_messages(messages: list[dict[str, Any]]) -> tuple[list[dict], list[str]]:
    calls: list[dict] = []
    loaded: list[str] = []
    tool_results: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "tool":
            tool_results[str(msg.get("tool_call_id"))] = str(msg.get("content", ""))
    for msg in messages:
        for tool_call in msg.get("tool_calls") or []:
            fn = tool_call.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "load_skill":
                result = tool_results.get(str(tool_call.get("id")), "")
                calls.append({"tool": name, "args": args, "result_preview": result[:500]})
                if not result.startswith("Error"):
                    skill_name = str(args.get("name") or "").strip()
                    if skill_name:
                        loaded.append(skill_name)
    return calls, loaded


def build_trace_from_agentlab_exp(exp_dir: Path, episode_id: int):
    """Convert one AgentLab experiment directory into CellularAgent EpisodeTrace."""

    from agent.loop import EpisodeTrace

    steps = _load_step_infos(exp_dir)
    summary = _read_json(exp_dir / "summary_info.json")
    goal = ""
    if steps:
        goal = str((steps[0].obs or {}).get("goal_text") or "")

    action_lines: list[str] = []
    tool_calls: list[dict] = []
    skills_loaded: list[str] = []
    for idx, step in enumerate(steps):
        action = str(getattr(step, "action", "") or "")
        if not action:
            continue
        next_error = ""
        if idx + 1 < len(steps):
            next_error = str((steps[idx + 1].obs or {}).get("last_action_error") or "")
        action_lines.append(f"{idx + 1}. {action}" + (f" -> error: {next_error}" if next_error else ""))
        tool_calls.append(
            {
                "tool": "browser_action",
                "args": {"action": action},
                "result_preview": f"Error: {next_error}" if next_error else "ok",
            }
        )
        agent_info = getattr(step, "agent_info", None)
        chat_messages = getattr(agent_info, "chat_messages", None) if agent_info else None
        if chat_messages:
            calls, loaded = _extract_tool_calls_from_messages(chat_messages)
            tool_calls.extend(calls)
            skills_loaded.extend(loaded)

    final = (
        f"AgentLab task finished. terminated={summary.get('terminated')} "
        f"truncated={summary.get('truncated')} reward={summary.get('cum_reward')} "
        f"err_msg={summary.get('err_msg')}"
    )
    trace = EpisodeTrace(task=goal)
    trace.messages = [
        {"role": "user", "content": goal},
        {
            "role": "assistant",
            "content": "BrowserGym action trace:\n" + "\n".join(action_lines[-60:]),
        },
    ]
    trace.tool_calls_log = tool_calls
    trace.skills_loaded = list(dict.fromkeys(skills_loaded))
    trace.final_response = final
    extra_evidence = [
        f"agentlab_exp_dir={exp_dir}",
        f"episode_id={episode_id}",
        f"n_steps={summary.get('n_steps')}",
        f"terminated={summary.get('terminated')}",
        f"truncated={summary.get('truncated')}",
        f"err_msg={summary.get('err_msg')}",
    ]
    return trace, float(summary.get("cum_reward") or 0.0), extra_evidence


def _single_task_exp_dir(study_dir: Path) -> Path:
    children = [path for path in study_dir.iterdir() if path.is_dir()]
    if len(children) != 1:
        raise RuntimeError(f"Expected exactly one AgentLab experiment dir under {study_dir}, got {children}")
    return children[0]


def _last_recorded_action(steps: list[Any]) -> str:
    for step in reversed(steps):
        action = str(getattr(step, "action", "") or "").strip()
        if action:
            return action
    return ""


def run_one_task(
    args: argparse.Namespace,
    task_id: str,
    skills_dir: Path,
    suffix: str,
    cognitive_mode: str,
    enabled_organs: str,
) -> Path:
    last_error = ""
    last_exp_dir: Path | None = None
    for attempt in range(1, args.task_retries + 1):
        study = build_pack_study(
            server_url=args.server_url,
            task_ids=[task_id],
            agent_name="ovoskill",
            model_key=args.model_key,
            max_steps=args.max_steps,
            headless=args.headless,
            avg_step_timeout=args.avg_step_timeout,
            cognitive_mode=cognitive_mode,
            enabled_organs=enabled_organs,
            max_tool_turns=args.max_tool_turns,
            skills_dir=str(skills_dir),
            suffix=f"{suffix}_attempt_{attempt}",
        )
        study.run(
            n_jobs=1,
            parallel_backend="sequential",
            strict_reproducibility=False,
            n_relaunch=1,
            exp_root=args.exp_root,
        )
        exp_dir = _single_task_exp_dir(Path(study.dir))
        last_exp_dir = exp_dir
        summary = _read_json(exp_dir / "summary_info.json")
        error = str(summary.get("err_msg") or "").strip()
        steps = _load_step_infos(exp_dir)
        final_action = _last_recorded_action(steps)
        if final_action.startswith(
            'report_infeasible("OvOSkills adapter could not produce an action:'
        ):
            error = "OvOSkills adapter produced no valid browser action"
        if not error or error.lower() == "nan":
            return exp_dir
        last_error = error
        LOGGER.warning(
            "Task %s attempt %d/%d failed: %s",
            task_id,
            attempt,
            args.task_retries,
            error.splitlines()[0],
        )
    assert last_exp_dir is not None
    LOGGER.error(
        "Task %s exhausted %d attempts; recording the final failed trajectory: %s",
        task_id,
        args.task_retries,
        last_error.splitlines()[0],
    )
    return last_exp_dir


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    if args.evolve_every < 1:
        raise ValueError("--evolve-every must be >= 1")
    if args.task_retries < 1:
        raise ValueError("--task-retries must be >= 1")

    _require_openrouter_if_needed(args.model_key)
    _check_server(args.server_url)
    patch_agentlab_error_report()
    os.environ.setdefault("AGENTLAB_EXP_ROOT", args.exp_root)

    root = _resolve_celluar_agent_root(args.celluar_agent_root)
    _add_pythonpath(root)
    configure_openrouter_environment(args.model_key)
    cognitive_mode, enabled_organs_tuple, cognitive_config = resolve_ablation(
        args.ablation,
        root,
    )
    enabled_organs = ",".join(enabled_organs_tuple)

    from agent.skills import SkillLoader
    from agent import AgentLoop
    from evolve import EvolveEngine
    from monitor.collector import ExperimentRecorder

    model_name = _safe_name(_model_id_from_key(args.model_key))
    variant = args.ablation.replace("_", "-")
    experiment = args.experiment or f"seabench-corpdesk-{variant}-{model_name}"
    monitor_root = Path(args.monitor_root).expanduser() if args.monitor_root else root / "monitor"
    run_dir = monitor_root / experiment
    reflection_dir = run_dir / "reflections"
    evolution_log = run_dir / "evolution" / "evolution_log.md"
    skills_work_dir = run_dir / "skills_work"

    source_skills = Path(args.skills_dir).expanduser().resolve() if args.skills_dir else root / "skills"
    if args.resume:
        if not run_dir.exists() or not skills_work_dir.exists():
            raise FileNotFoundError(
                f"Cannot resume missing experiment or skills directory: {run_dir}"
            )
    else:
        _copy_initial_skills(source_skills, skills_work_dir)

    recorded_episodes = _recorded_episode_ids(run_dir)
    evolved_after = _recorded_evolution_episodes(run_dir)
    initial_cycle_id = len(list((run_dir / "evolve_cycles").glob("cycle_*.json")))

    recorder = ExperimentRecorder(
        experiment_name=experiment,
        base_dir=monitor_root,
        config={
            "runner": "cwb.agentlab.run_corpdesk_ablation_evolve",
            "model": _model_id_from_key(args.model_key),
            "server_url": args.server_url,
            "start_index": args.start_index,
            "end_index": args.end_index,
            "evolve_every": args.evolve_every,
            "ablation": args.ablation,
            "cognitive_mode": cognitive_mode,
            "enabled_organs": list(enabled_organs_tuple),
            "task_retries": args.task_retries,
            "max_steps": args.max_steps,
            "max_tool_turns": args.max_tool_turns,
            "cognitive_config": cognitive_config.to_dict(),
        },
        save_messages=False,
        initial_cycle_id=initial_cycle_id,
        resume=args.resume,
        resume_info={
            "recorded_episodes": sorted(recorded_episodes),
            "recorded_evolution_episodes": sorted(evolved_after),
        },
    )
    loader = SkillLoader(skills_dir=skills_work_dir, cognitive_config=cognitive_config)
    reflection_agent = AgentLoop(
        skill_loader=loader,
        reflection_dir=reflection_dir,
        verbose=False,
        cognitive_config=cognitive_config,
        environment_runtime=_ReflectionOnlyEnvironmentRuntime(),
    )
    engine = EvolveEngine(
        skill_loader=loader,
        reflection_dir=reflection_dir,
        evolution_log=evolution_log,
        k=args.evolve_every,
        cognitive_config=cognitive_config,
    )

    if not args.resume:
        recorder.snapshot_skills("initial", loader.skills, seq=0)
        recorder.snapshot_skill_files(skills_work_dir, "initial", seq=0)

    task_ids = slice_task_ids(
        select_pack_task_ids("corpdesk_v1_", env="corpdesk"),
        args.start_index,
        args.end_index,
    )
    LOGGER.info("Starting %d train tasks with evolution every %d.", len(task_ids), args.evolve_every)
    LOGGER.info("Skills work dir: %s", skills_work_dir)
    LOGGER.info("Monitor dir: %s", run_dir)
    if args.resume:
        LOGGER.info(
            "Resuming with %d recorded episodes and %d evolution cycles.",
            len(recorded_episodes),
            initial_cycle_id,
        )

    for offset, task_id in enumerate(task_ids, start=1):
        global_ep = args.start_index + offset - 1
        cycle_boundary = offset % args.evolve_every == 0
        if global_ep in recorded_episodes:
            LOGGER.info("Skipping recorded episode %d: %s", global_ep, task_id)
            if cycle_boundary and global_ep not in evolved_after:
                LOGGER.info("Recovering missing evolution cycle after episode %d.", global_ep)
                result = engine.cycle()
                loader.reload()
                reflection_agent.reload()
                recorder.record_evolve_cycle(global_ep, result, 0.0)
                recorder.snapshot_skills(f"after_cycle_{global_ep:03d}", loader.skills, seq=global_ep)
                recorder.snapshot_skill_files(
                    skills_work_dir,
                    f"after_cycle_{global_ep:03d}",
                    seq=global_ep,
                )
                evolved_after.add(global_ep)
            continue
        LOGGER.info("Episode %d/%d: %s", offset, len(task_ids), task_id)
        exp_dir = run_one_task(
            args,
            task_id,
            skills_work_dir,
            suffix=f"corpdesk_{variant}_evolve_ep_{global_ep:03d}",
            cognitive_mode=cognitive_mode,
            enabled_organs=enabled_organs,
        )
        trace, outcome, evidence = build_trace_from_agentlab_exp(exp_dir, global_ep)
        reflection = reflection_agent.reflect(
            trace,
            outcome=outcome,
            extra_evidence=evidence,
            episode_id=global_ep,
        )
        recorder.record_episode(global_ep, trace.to_dict(), reflection, outcome)

        if cycle_boundary:
            LOGGER.info("Evolution cycle after episode %d.", global_ep)
            result = engine.cycle()
            loader.reload()
            reflection_agent.reload()
            recorder.record_evolve_cycle(global_ep, result, 0.0)
            recorder.snapshot_skills(f"after_cycle_{global_ep:03d}", loader.skills, seq=global_ep)
            recorder.snapshot_skill_files(skills_work_dir, f"after_cycle_{global_ep:03d}", seq=global_ep)
            evolved_after.add(global_ep)

    recorder.finalize()
    print(f"Monitor logs: {run_dir}")
    print(f"Skill snapshots: {run_dir / 'skill_files'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
