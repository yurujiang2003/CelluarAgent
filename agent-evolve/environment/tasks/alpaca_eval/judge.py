"""LLM-as-judge for AlpacaEval 1.0 / 2.0.

We deliberately do NOT pull in the upstream ``alpaca_eval`` Python
package. Reasons:

1. The official package is deeply tied to ``pandas`` / batched IO and
   wants to control the whole "load dataset → call model → call
   judge → aggregate" pipeline. Our framework already owns model
   generation (via ``AgentLoop`` and the env_step tool); the env just
   needs the judge call.

2. The official ``weighted_alpaca_eval_gpt4_turbo`` annotator relies
   on OpenAI's ``logprobs`` field, which OpenRouter's many providers
   (including the user's default GLM 5.1 endpoint) implement
   inconsistently. Asking the judge for the binary best-model
   identifier (``m`` or ``M``) is what AlpacaEval 1.0 already does
   and is robust across providers.

So this module:
- Renders the OFFICIAL judge prompt template
  (``alpaca_eval_clf_gpt4_turbo`` / classifier-style for both 1.0
  and 2.0 — the only difference between the two AlpacaEval
  variants in our integration is the **reference output set**, which
  in turn changes the difficulty).
- Calls the judge LLM via the OpenAI-compatible HTTP endpoint
  configured by ``ALPACAEVAL_JUDGE_API_KEY`` /
  ``ALPACAEVAL_JUDGE_BASE_URL`` (falling back to ``OPENAI_API_KEY``
  / ``OPENAI_BASE_URL``).
- Randomizes which side the candidate appears on (``m`` vs ``M``) per
  call and de-randomizes the verdict, so the judge can't acquire a
  position bias that would inflate or deflate the win rate.
- Returns a structured ``JudgeVerdict`` with ``preferred`` (``"agent"``
  / ``"reference"``), a binary ``win`` flag (1.0 / 0.0 — ties broken
  via random side), and the raw judge text for diagnostics.

Why one binary judge for both 1.0 and 2.0?
The user picked ``IFEval / AlpacaEval 1.0 / AlpacaEval 2.0`` for
**OOD evaluation** — what matters is whether the IFBench-evolved
skill makes the agent's response preferred over a strong reference,
on prompts the skill has never been trained against. The
length-controlled win rate (``weighted_*``) is interesting in
absolute terms but is NOT necessary for OOD comparisons of the
*same* base model with vs. without skills (length bias cancels out).
Keeping the judge call provider-agnostic also makes the eval
launcher much simpler to operate.
"""
from __future__ import annotations

import logging
import os
import random
import string
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# ─── Defaults & env var contract ──────────────────────────────────────
#
# Judge model — defaults to OpenAI's ``gpt-4o-mini-2024-07-18`` which:
# - is one of the official AlpacaEval 2.0 leaderboard annotators
#   (``weighted_alpaca_eval_gpt-4o-mini-2024-07-18``),
# - costs ~$0.15 / 1M input tokens and $0.60 / 1M output tokens, so
#   judging 100 prompts costs ~$0.05 (avg ~700 input toks / call,
#   1 output tok),
# - reaches >97% pairwise agreement with the gpt-4-turbo judge on
#   the public AlpacaEval annotation set.
# We kept the model id explicit (no float ``gpt-4o-mini``) so that
# results are reproducible across our cross-checkpoint evals — the
# floating alias would silently hot-swap whenever OpenAI rolls a new
# minor version.
_DEFAULT_JUDGE_MODEL = "gpt-4o-mini-2024-07-18"

# OpenRouter route for the same model (``openai/gpt-4o-mini``) — picked
# automatically when ``ALPACAEVAL_JUDGE_BASE_URL`` (or its fallback
# ``OPENAI_BASE_URL``) points at OpenRouter, since OpenRouter does not
# accept the dated ``gpt-4o-mini-2024-07-18`` slug.
_DEFAULT_JUDGE_MODEL_OPENROUTER = "openai/gpt-4o-mini"

_JUDGE_PROMPT_TEMPLATE = """\
<|im_start|>system
You are a highly efficient assistant, who evaluates and selects the \
best large language model (LLMs) based on the quality of their \
responses to a given instruction. This process will be used to create \
a leaderboard reflecting the most accurate and human-preferred answers.
<|im_end|>
<|im_start|>user
I require a leaderboard for various large language models. I'll \
provide you with prompts given to these models and their corresponding \
outputs. Your task is to assess these responses, and select the model \
that produces the best output from a human perspective.

## Instruction

{
    "instruction": \"\"\"INSTRUCTION_TOKEN\"\"\",
}

## Model Outputs

Here are the unordered outputs from the models. Each output is \
associated with a specific model, identified by a unique model \
identifier.

{
    {
        "model_identifier": "m",
        "output": \"\"\"OUTPUT_M_TOKEN\"\"\"
    },
    {
        "model_identifier": "M",
        "output": \"\"\"OUTPUT_BIG_M_TOKEN\"\"\"
    }
}

## Task

Evaluate the models based on the quality and relevance of their \
outputs, and select the model that generated the best output. Answer \
by providing the model identifier of the best model. We will use your \
output as the name of the best model, so make sure your output only \
contains one of the following model identifiers and nothing else (no \
quotes, no spaces, no new lines, ...): m or M.

## Best Model Identifier
<|im_end|>"""


@dataclass(frozen=True)
class JudgeVerdict:
    """Output of one judge call."""

    preferred: str  # "agent" | "reference"
    win: float  # 1.0 if agent preferred, 0.0 if reference, 0.5 only on parse-fail (tie)
    side_for_agent: str  # which slot the agent occupied: "m" or "M"
    judge_model: str
    judge_raw: str
    judge_error: str | None
    elapsed_s: float


def _split_im_messages(rendered: str) -> list[dict[str, str]]:
    """Parse the ``<|im_start|>role ... <|im_end|>`` template into a
    plain ``messages=[...]`` list the OpenAI SDK accepts.

    The official template uses Vicuna-style markers because the
    upstream package supports raw-completion endpoints too; we always
    use chat completions, so we have to split it ourselves.
    """
    out: list[dict[str, str]] = []
    parts = rendered.split("<|im_start|>")
    for part in parts:
        if not part.strip():
            continue
        head, _, body = part.partition("\n")
        role = head.strip()
        content = body.split("<|im_end|>")[0].rstrip()
        if role and content:
            out.append({"role": role, "content": content})
    return out


def _render_prompt(*, instruction: str, output_m: str, output_big_m: str) -> list[dict[str, str]]:
    rendered = (
        _JUDGE_PROMPT_TEMPLATE
        .replace("INSTRUCTION_TOKEN", instruction)
        .replace("OUTPUT_M_TOKEN", output_m)
        .replace("OUTPUT_BIG_M_TOKEN", output_big_m)
    )
    return _split_im_messages(rendered)


def _resolve_judge_config() -> tuple[str, str | None, str | None]:
    """Return ``(model, api_key, base_url)`` for the judge LLM.

    Resolution order (each tier overrides the next):
        1. ``ALPACAEVAL_JUDGE_*`` env vars (model / api_key / base_url)
        2. ``OPENAI_*`` env vars (re-uses the agent's OpenAI-compatible
           credentials so a single ``OPENROUTER`` token works for both
           agent generations and judge calls).
        3. Hard-coded defaults: ``gpt-4o-mini-2024-07-18`` against the
           default OpenAI endpoint (= no ``base_url``). Honours an
           OpenRouter ``base_url`` by switching to ``openai/gpt-4o-mini``.
    """
    api_key = os.getenv("ALPACAEVAL_JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("ALPACAEVAL_JUDGE_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    explicit_model = os.getenv("ALPACAEVAL_JUDGE_MODEL", "").strip()
    if explicit_model:
        model = explicit_model
    elif base_url and "openrouter" in base_url.lower():
        model = _DEFAULT_JUDGE_MODEL_OPENROUTER
    else:
        model = _DEFAULT_JUDGE_MODEL
    return model, api_key, base_url


def _parse_judge_text(text: str) -> str | None:
    """Return ``"m"``, ``"M"``, or ``None`` if the judge produced
    something we can't map to a side. We keep the parser strict on
    purpose so we can trace ambiguous responses in the verdict log
    instead of silently coercing them to a default side.
    """
    if not text:
        return None
    cleaned = text.strip()
    # Strip common boilerplate: backticks, quotes, "Answer:", etc.
    cleaned = cleaned.strip("`\"' ")
    # The model frequently repeats the schema header before answering.
    # Take the LAST non-empty line because that's typically the verdict.
    for line in reversed(cleaned.splitlines()):
        line = line.strip().strip("`\"' ").rstrip(string.punctuation).strip()
        if not line:
            continue
        if line == "m" or line == "M":
            return line
        # Sometimes the model writes "Best Model: m" or "Identifier: M".
        for marker in (": ", "= ", " is "):
            if marker in line:
                tail = line.rsplit(marker, 1)[-1].strip()
                if tail in {"m", "M"}:
                    return tail
        break
    return None


def _call_judge(
    messages: list[dict[str, str]],
    *,
    model: str,
    api_key: str | None,
    base_url: str | None,
    max_tokens: int = 4,
    temperature: float = 0.0,
    timeout: float = 60.0,
    retries: int = 3,
) -> tuple[str, str | None]:
    """Send the chat completion to the OpenAI-compatible judge endpoint.

    Returns ``(text, error)`` where ``error`` is ``None`` on success
    and the failure description otherwise. We use the openai SDK
    rather than raw HTTP so we automatically inherit auth headers and
    payload formatting (which differ slightly between OpenRouter,
    Anthropic-via-OAI, and direct OpenAI).
    """
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:  # pragma: no cover
        return "", f"openai SDK missing: {exc}"

    if not api_key:
        return "", "no judge api key (set ALPACAEVAL_JUDGE_API_KEY or OPENAI_API_KEY)"

    client_kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout, "max_retries": 0}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            if not content:
                # Some endpoints return empty content in the message
                # but the verdict in ``finish_reason`` / a tool call.
                # Treat as transient and retry.
                raise RuntimeError("empty judge response")
            return content, None
        except Exception as exc:
            last_err = exc
            if attempt >= retries:
                break
            time.sleep(min(2.0 * (2 ** (attempt - 1)), 8.0))
    return "", f"{type(last_err).__name__}: {last_err}"


def judge_pair(
    *,
    instruction: str,
    agent_output: str,
    reference_output: str,
    side_seed: int,
    judge_model: str | None = None,
) -> JudgeVerdict:
    """Run one pairwise comparison via the judge LLM.

    ``side_seed`` is used to deterministically decide whether the
    agent's response appears as ``m`` or ``M`` in the prompt — same
    seed → same side, so re-running the eval with cached LLM responses
    yields identical verdicts.
    """
    rng = random.Random(side_seed)
    side_for_agent = "m" if rng.random() < 0.5 else "M"
    if side_for_agent == "m":
        output_m, output_big_m = agent_output, reference_output
    else:
        output_m, output_big_m = reference_output, agent_output

    messages = _render_prompt(
        instruction=instruction,
        output_m=output_m,
        output_big_m=output_big_m,
    )

    auto_model, api_key, base_url = _resolve_judge_config()
    model = (judge_model or "").strip() or auto_model

    started = time.time()
    raw_text, err = _call_judge(
        messages,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )
    elapsed = time.time() - started

    parsed = _parse_judge_text(raw_text)
    if parsed is None:
        # Parse failure → record as tie (0.5) so the average win-rate
        # stays well-defined; the launcher logs ``judge_error`` so we
        # can quantify how often this happens.
        return JudgeVerdict(
            preferred="reference" if side_for_agent == "m" else "agent",  # arbitrary; only used when win=0.5
            win=0.5,
            side_for_agent=side_for_agent,
            judge_model=model,
            judge_raw=raw_text,
            judge_error=err or f"unparseable judge text: {raw_text[:120]!r}",
            elapsed_s=elapsed,
        )

    agent_won = parsed == side_for_agent
    return JudgeVerdict(
        preferred="agent" if agent_won else "reference",
        win=1.0 if agent_won else 0.0,
        side_for_agent=side_for_agent,
        judge_model=model,
        judge_raw=raw_text,
        judge_error=None,
        elapsed_s=elapsed,
    )


__all__ = ["JudgeVerdict", "judge_pair", "_resolve_judge_config"]
