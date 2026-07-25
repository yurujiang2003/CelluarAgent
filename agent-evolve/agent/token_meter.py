"""Opt-in measured-token metering.

This module records the *realized* token usage of each LLM call to a JSONL
file so ablation runs can report measured token spend. It exists because the
per-call ``max_tokens`` caps are identical across cognitive modes (8000 for the
agent loop, 2000 for reflection, 4000 for evolution) — this captures what was
actually consumed, which is what a compute-cost comparison needs.

Design contract (must not affect existing logic):

* Completely inert unless the ``TOKEN_METER_LOG`` environment variable points
  at a writable file path. When unset, ``record()`` returns immediately.
* Never raises: any extraction/IO error is swallowed so metering can never
  perturb a training/eval run.
* Never touches the response object or any return value — callers pass the raw
  provider response purely for read-only usage extraction.

Each recorded line is a JSON object::

    {"ts": 1690000000.0, "pid": 12345, "model": "z-ai/glm-5.1",
     "max_tokens_cap": 2000, "call": "reflection",
     "prompt_tokens": 812, "completion_tokens": 143, "total_tokens": 955}

``max_tokens_cap`` doubles as a phase proxy for post-hoc bucketing when the
call site does not pass an explicit ``call`` label (8000→agent loop,
2000→reflection, 4000→evolution).
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

_LOCK = threading.Lock()


def enabled() -> bool:
    return bool((os.getenv("TOKEN_METER_LOG", "") or "").strip())


def _log_path() -> str | None:
    p = (os.getenv("TOKEN_METER_LOG", "") or "").strip()
    return p or None


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_usage(raw: Any) -> dict | None:
    """Pull token counts from an OpenAI-/Anthropic-style usage object.

    Returns ``None`` when no usage information is available (e.g. Gemini's
    ``usage_metadata`` is intentionally not handled — those backends are not
    used for the metered ablations).
    """
    usage = _get(raw, "usage")
    if usage is None:
        return None

    prompt = _get(usage, "prompt_tokens")
    completion = _get(usage, "completion_tokens")
    total = _get(usage, "total_tokens")

    # Anthropic-style fallback (input_tokens / output_tokens).
    if prompt is None and completion is None:
        prompt = _get(usage, "input_tokens")
        completion = _get(usage, "output_tokens")

    if prompt is None and completion is None and total is None:
        return None

    p = int(prompt) if prompt is not None else None
    c = int(completion) if completion is not None else None
    if total is not None:
        t = int(total)
    else:
        t = (p or 0) + (c or 0)
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}


def record(raw: Any, *, model: str, max_tokens: int, call: str = "") -> None:
    """Append one usage line to ``TOKEN_METER_LOG`` (no-op when unset)."""
    path = _log_path()
    if not path:
        return
    try:
        usage = _extract_usage(raw)
        if usage is None:
            return
        row = {
            "ts": round(time.time(), 3),
            "pid": os.getpid(),
            "model": model,
            "max_tokens_cap": max_tokens,
            "call": call,
            **usage,
        }
        line = json.dumps(row, ensure_ascii=False)
        with _LOCK:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        # Metering must never break a run.
        return


__all__ = ["record", "enabled"]
