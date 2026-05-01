from __future__ import annotations

import logging
import os
import time
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

# Transient-failure retry defaults. GEPA's reflection step is the only LLM
# call inside the inner optimizer loop, so a single 5xx / connection-reset
# would otherwise kill a 20-hour run. Defaults match agent.llm_provider so
# both layers behave consistently.
_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "3"))
_RETRY_BASE_SLEEP = float(os.getenv("LLM_RETRY_BASE_SLEEP", "2.0"))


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

        last_err: Exception | None = None
        completion = None
        for attempt in range(1, _RETRY_ATTEMPTS + 1):
            try:
                completion = self.client.chat.completions.create(**kwargs)
                if completion is None or not getattr(completion, "choices", None):
                    raise RuntimeError(
                        f"empty response (choices={getattr(completion, 'choices', 'missing')})"
                    )
                break
            except Exception as exc:
                last_err = exc
                if attempt >= _RETRY_ATTEMPTS:
                    raise RuntimeError(
                        f"OpenRouter reflection LM failed after {attempt} attempts: {exc}"
                    ) from exc
                sleep_s = _RETRY_BASE_SLEEP * (2 ** (attempt - 1))
                logger.warning(
                    "OpenRouter reflection LM attempt %d/%d failed (%s); "
                    "retrying in %.1fs",
                    attempt, _RETRY_ATTEMPTS, exc, sleep_s,
                )
                time.sleep(sleep_s)

        assert completion is not None  # loop guarantees either set or raise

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
