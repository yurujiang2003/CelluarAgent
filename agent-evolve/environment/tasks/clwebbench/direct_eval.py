"""Shared direct-evaluation helpers for CLWebBench.

This path bypasses the env_* tool loop entirely: the model receives a single
task observation JSON and must return the final JSON state/action directly.
The submitted payload is then scored via ``CLWebBenchEnvironment.step()``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def extract_json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for start, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("model output did not contain a JSON object")


def build_direct_prompt(observation: dict[str, Any]) -> str:
    return (
        "Read the action schema carefully, submit strict JSON only, and ensure the response "
        "matches the required state keys for the current environment.\n\n"
        "CLWebBench task observation (JSON):\n"
        f"{json.dumps(observation, ensure_ascii=False, indent=2)}\n"
    )


def build_json_retry_prompt() -> str:
    return (
        "Your previous response was not a parseable JSON object.\n"
        "Return ONLY the final JSON object now. No markdown, no explanation, no code fence.\n"
        "The response must start with `{` and end with `}`."
    )


def format_step_status(step: dict[str, Any]) -> str:
    return (
        f"CLWebBench: env={step.get('env')} task_id={step.get('task_id')} "
        f"reward_mode={step.get('reward_mode', 'binary')} "
        f"reward={float(step.get('reward', 0.0) or 0.0):.3f} "
        f"binary={float(step.get('binary_reward', 0.0) or 0.0):.3f} "
        f"fractional={float(step.get('fractional_reward', 0.0) or 0.0):.3f} "
        f"correct={bool(step.get('correct', False))} details={step.get('details')}"
    )


def run_direct_clwebbench_episode(
    *,
    task_id: str,
    env_name: str,
    skills_dir: Path,
    extra_prompt: str = "",
    reward_mode: str | None = None,
    clwebbench_root: str | None = None,
    model: str | None = None,
    max_tokens: int = 8000,
    max_turns: int = 1,
    save_messages: bool = False,
) -> dict[str, Any]:
    from agent import AgentLoop
    from agent.llm_provider import ChatCompletionParams
    from agent.skills import SkillLoader
    from environment import EnvironmentRuntime
    from environment.tasks.clwebbench.env import CLWebBenchEnvironment

    resolved_reward_mode = reward_mode or os.getenv("CLWEBBENCH_REWARD_MODE", "binary")
    env = CLWebBenchEnvironment(Path(clwebbench_root) if clwebbench_root else None)
    observation = env.reset(
        env=env_name,
        task_id=task_id,
        split="all",
        shuffle=False,
        limit=1,
        reward_mode=resolved_reward_mode,
        clwebbench_root=clwebbench_root,
    )
    prompt = build_direct_prompt(observation)
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

    agent = AgentLoop(
        skill_loader=SkillLoader(skills_dir=skills_dir),
        environment_runtime=EnvironmentRuntime(active_task=None),
        max_turns=max_turns,
        verbose=False,
        preload_skill_layer="learned",
    )
    system_prompt = agent.system_prompt
    if extra_prompt.strip():
        system_prompt = (
            f"{system_prompt}\n\n"
            "Additional benchmark strategy instructions:\n"
            f"{extra_prompt.strip()}\n"
        )

    response = agent._provider.chat_completions_create(
        ChatCompletionParams(
            model=model or os.getenv("MODEL_ID") or "gpt-4o",
            messages=[{"role": "system", "content": system_prompt}] + messages,
            tools=None,
            max_tokens=max_tokens,
        )
    )
    output_text = response.message.content or ""
    messages.append({"role": "assistant", "content": output_text})
    try:
        payload = extract_json_object(output_text)
    except ValueError:
        messages.append({"role": "user", "content": build_json_retry_prompt()})
        response = agent._provider.chat_completions_create(
            ChatCompletionParams(
                model=model or os.getenv("MODEL_ID") or "gpt-4o",
                messages=[{"role": "system", "content": system_prompt}] + messages,
                tools=None,
                max_tokens=max_tokens,
            )
        )
        output_text = response.message.content or ""
        messages.append({"role": "assistant", "content": output_text})
        payload = extract_json_object(output_text)

    step = env.step(answer=payload)
    result: dict[str, Any] = {
        "task_id": task_id,
        "observation": observation,
        "task_prompt": prompt,
        "output_text": output_text,
        "submitted_answer": payload,
        "env_step": step,
        "status_line": format_step_status(step),
    }
    if save_messages:
        result["messages"] = messages
    return result


__all__ = [
    "build_direct_prompt",
    "build_json_retry_prompt",
    "extract_json_object",
    "format_step_status",
    "run_direct_clwebbench_episode",
]
