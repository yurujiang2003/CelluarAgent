"""
LLM client for optimization calls (prompt mutation, gradient, feedback).
Uses OpenRouter directly via openai SDK.
"""
from __future__ import annotations

import os
from typing import Optional

import openai


def _get_client() -> openai.OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    return openai.OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )


_DRY_RUN: bool = False  # set to True to skip real LLM calls (testing loop structure)

_DRY_RUN_COUNTER = 0

def set_dry_run(enabled: bool) -> None:
    global _DRY_RUN
    _DRY_RUN = enabled


def llm_call(
    system: str,
    user: str,
    model: str = "qwen/qwen3-30b-a3b-instruct-2507",
    temperature: float = 0.7,
    max_tokens: int = 2000,
) -> str:
    """Single LLM call; returns the assistant's text response."""
    global _DRY_RUN_COUNTER
    if _DRY_RUN:
        # Return a deterministic stub so optimization loops can complete
        _DRY_RUN_COUNTER += 1
        # Return something that looks like a prepend (non-empty, varies by call)
        stubs = [
            "Navigate carefully, verify page state before submitting forms.",
            "Check available actions before clicking. Use report_infeasible only as last resort.",
            "Read task instructions fully. Confirm each step completed before proceeding.",
            "===SPLIT===".join([
                "Verify form fields before submission.",
                "Always check current page URL to confirm navigation succeeded.",
                "Use search functionality before browsing manually.",
            ]),
        ]
        return stubs[_DRY_RUN_COUNTER % len(stubs)]
    client = _get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"reasoning": {"enabled": False}},
    )
    return resp.choices[0].message.content or ""


# ── Shared prompt snippets ─────────────────────────────────────────────────

_SEABENCH_CONTEXT = """
You are helping optimize the system-prompt prepend for a web-browsing agent evaluated
on SeaBench (a corporate-desk / shopping benchmark). The agent interacts with a live web
UI to complete multi-step tasks (e.g. asset management, ticket resolution, order fulfilment).

The prepend is injected at the HEAD of the agent's system prompt every episode. It should
contain compact, actionable guidance that helps the agent handle common failure patterns.
Keep it under 400 words; concrete procedures outperform vague advice.
""".strip()

_TASK_FORMAT_NOTE = """
Format your output as plain text only — no JSON, no markdown code fences, no extra commentary.
The entire response will be used verbatim as the new prepend.
""".strip()
