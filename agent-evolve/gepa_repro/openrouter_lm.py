from __future__ import annotations

import os
import time
from typing import Any

from openai import OpenAI


class OpenRouterDirectLM:
    """GEPA-compatible reflection LM that talks to OpenRouter directly."""

    def __init__(
        self,
        model: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = 2000,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._total_cost: float = 0.0
        self._total_tokens_in: int = 0
        self._total_tokens_out: int = 0

        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required for OpenRouterDirectLM. "
                "Expected an OpenRouter key such as sk-or-v1-..."
            )

        default_headers = {}
        referer = os.getenv("OPENROUTER_HTTP_REFERER", "").strip()
        title = os.getenv("OPENROUTER_X_TITLE", "").strip()
        if referer:
            default_headers["HTTP-Referer"] = referer
        if title:
            default_headers["X-Title"] = title

        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            default_headers=default_headers or None,
        )

    @property
    def total_cost(self) -> float:
        return self._total_cost

    @property
    def total_tokens_in(self) -> int:
        return self._total_tokens_in

    @property
    def total_tokens_out(self) -> int:
        return self._total_tokens_out

    def __call__(self, prompt: str | list[dict[str, Any]]) -> str:
        if isinstance(prompt, str):
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        else:
            messages = prompt

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens

        # Bounded retry: 3 attempts with backoff. On exhaustion we re-raise
        # the last exception — never return "" silently, because GEPA's DE
        # algorithm cannot distinguish "model said nothing" from "infra failed"
        # and would corrupt the run with a 0-fitness candidate.
        completion = None
        for attempt in range(1, 4):
            try:
                completion = self.client.chat.completions.create(**kwargs)
                choices = getattr(completion, "choices", None)
                if not choices:
                    raise RuntimeError(
                        f"OpenRouter returned empty/null choices (attempt {attempt}/3)"
                    )
                break
            except Exception as e:
                print(
                    f"[OpenRouterDirectLM] attempt {attempt}/3 failed: "
                    f"{type(e).__name__}: {str(e)[:200]}",
                    flush=True,
                )
                if attempt == 3:
                    raise
                time.sleep(2 * attempt)

        usage = getattr(completion, "usage", None)
        if usage is not None:
            self._total_tokens_in += getattr(usage, "prompt_tokens", 0) or 0
            self._total_tokens_out += getattr(usage, "completion_tokens", 0) or 0

        # OpenRouter cost is not always exposed in a stable SDK field.
        # Keep the interface compatible with GEPA and treat unavailable cost as 0.
        return completion.choices[0].message.content or ""

    def __repr__(self) -> str:
        return (
            f"OpenRouterDirectLM(model={self.model!r}, "
            f"temperature={self.temperature!r}, max_tokens={self.max_tokens!r})"
        )
