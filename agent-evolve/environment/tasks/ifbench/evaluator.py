"""IFBench evaluator wrapper.

Thin shim around the vendored ``ifbench_lib`` so the env / runtime layer
never has to know about ``InputExample`` / ``prompt_to_response``
plumbing. We always run **both** strict and loose evaluation: the
upstream paper reports prompt-level **loose** accuracy (it allows the
model to wrap its answer with one preamble line / closing line and to
emit ``*`` for emphasis), so loose is what we use for the reward
signal. Strict is kept around for diagnostics.

Why call upstream's ``test_instruction_following_*`` directly?
The two functions encode several IFBench-specific quirks (kwargs
filtering, the "prompt" kwarg auto-rebuild, how an empty response is
treated as a hard fail) that a fresh re-implementation could subtly
diverge from. Re-using the upstream functions makes scoring
**bit-identical** to the official run_eval.py harness.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .ifbench_lib import evaluation_lib


@dataclass
class IFBenchVerdict:
    """Per-sample evaluation outcome (strict + loose)."""

    strict_pass: bool
    loose_pass: bool
    strict_per_instruction: list[bool]
    loose_per_instruction: list[bool]
    response: str
    instruction_id_list: list[str]


def evaluate_response(
    *,
    prompt: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
    response: str | None,
) -> IFBenchVerdict:
    """Run IFBench's strict + loose evaluators on one (prompt, response).

    ``kwargs_list`` mirrors the dataset shape (one dict per instruction
    id, full schema with ``None`` for unused fields). The upstream
    strict evaluator drops ``None``-valued keys before invoking
    ``build_description``; the loose one keeps them. We pass both
    through unchanged.

    A ``None`` / empty response is mapped to "all instructions fail",
    matching upstream's loose-eval guard (and a defensive extension to
    strict, where the original code would otherwise crash on
    ``response.strip()`` for ``None``).
    """
    inp = evaluation_lib.InputExample(
        key=0,
        instruction_id_list=list(instruction_id_list),
        prompt=prompt,
        kwargs=[dict(kw) for kw in kwargs_list],
    )

    response_text = response if isinstance(response, str) else ""
    prompt_to_response = {prompt: response_text}

    if not response_text or not response_text.strip():
        n = len(instruction_id_list)
        return IFBenchVerdict(
            strict_pass=False,
            loose_pass=False,
            strict_per_instruction=[False] * n,
            loose_per_instruction=[False] * n,
            response=response_text,
            instruction_id_list=list(instruction_id_list),
        )

    strict_out = evaluation_lib.test_instruction_following_strict(inp, prompt_to_response)
    loose_out = evaluation_lib.test_instruction_following_loose(inp, prompt_to_response)

    return IFBenchVerdict(
        strict_pass=bool(strict_out.follow_all_instructions),
        loose_pass=bool(loose_out.follow_all_instructions),
        strict_per_instruction=list(strict_out.follow_instruction_list),
        loose_per_instruction=list(loose_out.follow_instruction_list),
        response=response_text,
        instruction_id_list=list(instruction_id_list),
    )


__all__ = ["IFBenchVerdict", "evaluate_response"]
