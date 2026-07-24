from __future__ import annotations

import os
from typing import Any

from openai import OpenAI


class OpenRouterDirectLLM:
    """Simple chat wrapper for EvoPrompt that talks to OpenRouter directly."""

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

        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required for OpenRouterDirectLLM. "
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

    def chat(self, *, system: str, user: str, max_tokens: int | None = None) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resolved_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if resolved_max_tokens is not None:
            kwargs["max_tokens"] = resolved_max_tokens

        completion = self.client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content or ""

    def __repr__(self) -> str:
        return (
            f"OpenRouterDirectLLM(model={self.model!r}, "
            f"temperature={self.temperature!r}, max_tokens={self.max_tokens!r})"
        )
