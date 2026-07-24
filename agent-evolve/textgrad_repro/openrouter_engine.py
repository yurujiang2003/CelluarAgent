from __future__ import annotations

import os
from typing import List, Union

import platformdirs
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from textgrad.engine.base import CachedEngine, EngineLM
from textgrad.engine.engine_utils import get_image_type_from_bytes


class OpenRouterDirectEngine(EngineLM, CachedEngine):
    """A minimal TextGrad-compatible engine that uses OpenRouter directly."""

    DEFAULT_SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."

    def __init__(
        self,
        model_string: str,
        *,
        system_prompt: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        is_multimodal: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> None:
        root = platformdirs.user_cache_dir("textgrad")
        cache_path = os.path.join(root, f"cache_openrouter_{model_string.replace('/', '_')}.db")
        CachedEngine.__init__(self, cache_path=cache_path)

        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.model_string = model_string
        self.is_multimodal = is_multimodal
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required for OpenRouterDirectEngine. "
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

    @retry(wait=wait_random_exponential(min=1, max=5), stop=stop_after_attempt(5))
    def generate(
        self,
        content: Union[str, List[Union[str, bytes]]],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        **_: object,
    ) -> str:
        resolved_temperature = self.temperature if temperature is None else temperature
        resolved_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        resolved_top_p = self.top_p if top_p is None else top_p
        if isinstance(content, str):
            return self._generate_from_single_prompt(
                content,
                system_prompt=system_prompt,
                temperature=resolved_temperature,
                max_tokens=resolved_max_tokens,
                top_p=resolved_top_p,
            )
        return self._generate_from_multiple_input(
            content,
            system_prompt=system_prompt,
            temperature=resolved_temperature,
            max_tokens=resolved_max_tokens,
            top_p=resolved_top_p,
        )

    def __call__(self, prompt: Union[str, List[Union[str, bytes]]], **kwargs: object) -> str:
        return self.generate(prompt, **kwargs)

    def _cache_key(self, system_prompt: str, payload: str) -> str:
        return system_prompt + payload

    def _format_content(self, content: List[Union[str, bytes]]) -> list[dict]:
        import base64

        formatted_content = []
        for item in content:
            if isinstance(item, bytes):
                if not self.is_multimodal:
                    raise NotImplementedError("This OpenRouterDirectEngine instance is not multimodal.")
                image_type = get_image_type_from_bytes(item)
                base64_image = base64.b64encode(item).decode("utf-8")
                formatted_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/{image_type};base64,{base64_image}"},
                    }
                )
            elif isinstance(item, str):
                formatted_content.append({"type": "text", "text": item})
            else:
                raise ValueError(f"Unsupported input type: {type(item)}")
        return formatted_content

    def _generate_from_single_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> str:
        sys_prompt_arg = system_prompt or self.system_prompt
        cache_key = self._cache_key(sys_prompt_arg, prompt)
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            return cache_or_none

        kwargs = {
            "model": self.model_string,
            "messages": [
                {"role": "system", "content": sys_prompt_arg},
                {"role": "user", "content": prompt},
            ],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if top_p is not None:
            kwargs["top_p"] = top_p

        response = self.client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content or ""
        self._save_cache(cache_key, text)
        return text

    def _generate_from_multiple_input(
        self,
        content: List[Union[str, bytes]],
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> str:
        import json

        sys_prompt_arg = system_prompt or self.system_prompt
        formatted_content = self._format_content(content)
        cache_key = self._cache_key(sys_prompt_arg, json.dumps(formatted_content, ensure_ascii=False))
        cache_or_none = self._check_cache(cache_key)
        if cache_or_none is not None:
            return cache_or_none

        kwargs = {
            "model": self.model_string,
            "messages": [
                {"role": "system", "content": sys_prompt_arg},
                {"role": "user", "content": formatted_content},
            ],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if top_p is not None:
            kwargs["top_p"] = top_p

        response = self.client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content or ""
        self._save_cache(cache_key, text)
        return text
