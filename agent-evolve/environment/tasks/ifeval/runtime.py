"""IFEval runtime helpers.

Identical contract to ``ifbench/runtime.py``: exposes ``resolve_ifeval``
which returns the ``RuntimeTaskHandler`` the framework loop needs:
  * ``build_episode_task`` — produces the per-episode prompt the agent
    sees (workflow scaffolding + tool call recipe).
  * ``extract_outcome`` — pulls the loose-pass reward from the last
    ``env_step`` result so the framework's score plumbing is reused.
  * ``format_episode_status`` — short one-liner used in launcher logs.
  * ``build_evidence`` — per-instruction pass/fail breakdown for
    Reflexion / TextGrad reflection loops.

Routing is via ``ifeval`` or ``ifeval:<split>`` so callers can pin a
split (train / val / test / full) without touching env vars; env vars
remain the canonical override channel for parallel workers spawned by
the BenchmarkAdapter.
"""
from __future__ import annotations

import json
import os
from typing import Any

from .env import DEFAULT_DATASET, DEFAULT_SPLIT


def build_single_episode_task_prompt(
    *,
    split: str,
    seed: int,
    shuffle: bool = False,
    limit: int = 1,
    dataset: str = DEFAULT_DATASET,
    local_dataset: str | None = None,
) -> str:
    """Return the user-facing instructions the agent receives per episode.

    Same prompt-hardening as IFBench:
    - puts a CRITICAL block ABOVE the workflow,
    - explicitly tells the model that chat text is IGNORED,
    - moves "close the episode with a short chat message" AFTER
      env_step so it cannot be confused with submission.
    """
    shuffle_str = "true" if shuffle else "false"
    local_arg = f", local_dataset='{local_dataset}'" if local_dataset else ""
    return (
        "You will solve exactly ONE IFEval instruction-following problem using tools.\n"
        "\n"
        "CRITICAL — how this task is scored:\n"
        "- The verifier ONLY sees the string you pass to env_step(answer=...).\n"
        "- Your chat content / reasoning / assistant text is IGNORED.\n"
        "- Skipping env_step = automatic score 0, even if the answer text in your\n"
        "  chat response is perfect. There is no other submission channel.\n"
        "\n"
        "Rules:\n"
        "- Use the env_* tools only (env_reset, env_observe, env_step, env_next).\n"
        "- Do NOT use bash/read/write/edit.\n"
        "- The verifier is strict: every constraint named in the prompt is checked\n"
        "  by a deterministic Python function (exact word counts, specific\n"
        "  keywords, character-level layout, punctuation, language, etc.).\n"
        "- The `answer` string you pass to env_step MUST be ONLY the answer text\n"
        "  — no preamble, explanation, headers, code fences, or markdown\n"
        "  decoration. Any extra characters change the layout the verifier sees.\n"
        "\n"
        "Workflow:\n"
        f"1) Call env_reset(task='ifeval', split='{split}', seed={seed}, "
        f"shuffle={shuffle_str}, limit={limit}, dataset='{dataset}'{local_arg})\n"
        "2) Call env_observe() to read the prompt + the list of instruction IDs\n"
        "   that will be checked.\n"
        "3) Internally compose a response that satisfies EVERY constraint. Do\n"
        "   NOT emit this response as chat text — keep it in working memory.\n"
        "4) Call env_step(answer=YOUR_RESPONSE). This is THE submission.\n"
        "5) The episode is complete. Return a short acknowledgement (or empty\n"
        "   chat) — the verifier has already seen your answer via env_step.\n"
        "\n"
        "Common failure mode to avoid: writing the answer as chat text and\n"
        "stopping without calling env_step. The harness will record score 0\n"
        "for that episode. If you have composed an answer, you MUST pass it\n"
        "through env_step(answer=...).\n"
    )


def _extract_last_step_result(trace: Any) -> dict[str, Any]:
    """Recover the last env_step verdict from the episode trace.

    Mirrors ``ifbench.runtime._extract_last_step_result`` — see that
    function's docstring for the truncation-fallback rationale.
    """
    from .env import get_last_verdict

    saw_env_step = False
    for tc in reversed(getattr(trace, "tool_calls_log", []) or []):
        if tc.get("tool") != "env_step":
            continue
        saw_env_step = True

        try:
            data = json.loads(tc.get("result_preview", "{}"))
        except Exception:
            data = {}

        if isinstance(data, dict) and data.get("task") == "ifeval" and "reward" in data:
            return data

        cached = get_last_verdict()
        if cached and cached.get("task") == "ifeval":
            return cached

        break

    if not saw_env_step:
        return {}
    return {}


def resolve_ifeval(task: str) -> Any:
    """Return a ``RuntimeTaskHandler`` for ``ifeval`` / ``ifeval:<split>``.

    Env vars take precedence over the URI suffix when both are set,
    matching how IFBench/SWE-Bench resolve their pool overrides — this
    lets parallel workers spawned by ``run_episodes_for_prompt`` pin a
    split via ``IFEVAL_SPLIT`` regardless of the cached task string.
    """
    from ..runtime import RuntimeTaskHandler

    raw = (task or "").strip().lower()
    if raw != "ifeval" and not raw.startswith("ifeval:"):
        return None

    split = os.getenv("IFEVAL_SPLIT", DEFAULT_SPLIT)
    if raw.startswith("ifeval:"):
        split_from_uri = raw.split(":", 1)[1].strip()
        if split_from_uri:
            split = split_from_uri
    if (env_split := os.getenv("IFEVAL_SPLIT", "").strip()):
        split = env_split

    seed_base = int(os.getenv("IFEVAL_SEED", "0"))
    shuffle = os.getenv("IFEVAL_SHUFFLE", "0").strip().lower() in {"1", "true", "yes"}
    dataset = os.getenv("IFEVAL_DATASET", DEFAULT_DATASET)
    local_dataset = os.getenv("IFEVAL_LOCAL_DATASET") or None

    def build_episode_task(ep_index_1_based: int) -> str:
        return build_single_episode_task_prompt(
            split=split,
            seed=seed_base + ep_index_1_based - 1,
            shuffle=shuffle,
            dataset=dataset,
            local_dataset=local_dataset,
        )

    def extract_outcome(trace: Any) -> float | None:
        data = _extract_last_step_result(trace)
        return float(data.get("reward", 0.0) or 0.0)

    def format_episode_status(trace: Any) -> str | None:
        data = _extract_last_step_result(trace)
        if not data:
            return "IFEval: no env_step result found"
        ids = data.get("instruction_id_list") or []
        # Headline metric is **prompt-level loose accuracy**; expose
        # it explicitly as ``score=0|1`` so the launcher's status
        # trim (inherited from SWE-Bench) lands on the training
        # reward instead of a per-instruction fraction.
        reward_bit = 1 if bool(data.get("loose_pass", False)) else 0
        return (
            f"IFEval: split={split} id={data.get('id')} "
            f"loose_pass={bool(data.get('loose_pass', False))} "
            f"strict_pass={bool(data.get('strict_pass', False))} "
            f"loose_pct={float(data.get('loose_score', 0.0)):.2f} "
            f"strict_pct={float(data.get('strict_score', 0.0)):.2f} "
            f"score={reward_bit} n_instr={len(ids)}"
        )

    def build_evidence(trace: Any) -> list[str]:
        """Per-instruction pass/fail breakdown for reflection loops."""
        data = _extract_last_step_result(trace)
        if not data:
            return []
        ids = data.get("instruction_id_list") or []
        loose = data.get("loose_per_instruction") or []
        strict = data.get("strict_per_instruction") or []
        out: list[str] = []
        for i, iid in enumerate(ids):
            l = bool(loose[i]) if i < len(loose) else False
            s = bool(strict[i]) if i < len(strict) else False
            out.append(f"{iid}: loose_pass={l} strict_pass={s}")
        return out

    return RuntimeTaskHandler(
        name="ifeval",
        build_episode_task=build_episode_task,
        extract_outcome=extract_outcome,
        format_episode_status=format_episode_status,
        build_evidence=build_evidence,
    )


__all__ = ["build_single_episode_task_prompt", "resolve_ifeval"]
