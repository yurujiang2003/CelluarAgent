"""LLM provider abstraction.

This module decouples the runtime/evolution logic from any single SDK.
`AgentLoop` and `EvolveEngine` call a normalized interface, while different
providers (OpenAI/Anthropic/Gemini/...) can be selected via env vars.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

# Submodule import (not ``from agent import token_meter``) so this stays safe
# during the partial initialisation of the ``agent`` package — ``agent/__init__``
# imports ``loop`` → ``llm_provider`` before ``token_meter`` is bound as an
# attribute of the package.
import agent.token_meter as token_meter

logger = logging.getLogger(__name__)

# Transient-failure retry defaults. In practice a multi-hour evolve loop with
# 100-turn episodes makes ~1000s of LLM calls; even a 0.1% per-call failure
# rate becomes a high cumulative probability of at least one flake. Retry
# absorbs the common case (empty choices, transient 5xx, connection reset)
# without asking the outer harness to care.
_LLM_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "3"))
_LLM_RETRY_BASE_SLEEP = float(os.getenv("LLM_RETRY_BASE_SLEEP", "2.0"))
# Per-call HTTP timeout in seconds. Without this, certain failure modes
# (Cloudflare CLOSE-WAIT mid-stream, half-open connections) hang the openai
# SDK forever — observed in production with sockets stuck in CLOSE-WAIT
# while the Python process waited indefinitely for a response that never
# came. 300s lets the longest legitimate reasoning-model call complete
# (DeepSeek/GLM-5.1 thinking can take 60-180s) while putting a hard ceiling
# on hangs. Our outer retry loop handles the resulting timeout exception.
_LLM_HTTP_TIMEOUT = float(os.getenv("LLM_HTTP_TIMEOUT", "300.0"))

# Per-request HTTP timeout in seconds. Without this, openai SDK's default is
# 600s (10 min) and the SDK also silently retries internally up to 2 times —
# combined with our own ``_LLM_RETRY_ATTEMPTS`` loop a single hung call could
# block a worker for 90+ minutes when a TCP half-open / stalled-read happens
# (OpenRouter shows the request as "complete" on its side, but the response
# bytes never reach us). 120s per attempt + our 3 attempts = 6 min upper
# bound, which is long enough for any real reasoning model and short enough
# that a real network issue doesn't silently eat a training cycle.
_LLM_REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT", "120"))


def _reasoning_extra_body(model: str) -> dict[str, Any] | None:
    """Return provider-specific reasoning controls for OpenAI-compatible APIs.

    Default behavior is intentionally to send nothing.  This only disables
    reasoning for models explicitly listed in LLM_REASONING_DISABLED_MODELS.
    """
    disabled_models = {
        item.strip().lower()
        for item in os.getenv("LLM_REASONING_DISABLED_MODELS", "").split(",")
        if item.strip()
    }
    if model.strip().lower() in disabled_models:
        return {"reasoning": {"enabled": False}}
    return None


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool call."""

    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class AssistantMessage:
    """Normalized assistant message returned by provider."""

    content: str
    tool_calls: list[ToolCall]


@dataclass(frozen=True)
class ChatCompletionResponse:
    """Normalized chat completion response."""

    message: AssistantMessage
    finish_reason: str | None
    raw: Any = None


@dataclass(frozen=True)
class ChatCompletionParams:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    max_tokens: int = 8000


class BaseLLMProvider:
    """Provider interface. Implementations must return normalized response."""

    name: str = "base"

    def chat_completions_create(self, params: ChatCompletionParams) -> ChatCompletionResponse:  # pragma: no cover
        raise NotImplementedError


class OpenAIProvider(BaseLLMProvider):
    name = "openai"

    def __init__(self):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "OpenAIProvider requires the `openai` package. "
                "Install it with: pip install openai"
            ) from e

        self._client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            # Cap per-request wall time so a stalled TCP read cannot block
            # an episode worker indefinitely. Our outer retry loop handles
            # transient timeouts; disable the SDK's own retries to avoid
            # compounding wait times (``3 * 2 = 6 attempts`` → minutes).
            timeout=_LLM_REQUEST_TIMEOUT,
            max_retries=0,
        )

    @staticmethod
    def _should_stream(params: ChatCompletionParams) -> bool:
        if params.tools:
            return False
        flag = os.getenv("LLM_STREAM", "").strip().lower()
        if flag in {"1", "true", "yes"}:
            return True
        if flag in {"0", "false", "no"}:
            return False
        base_url = os.getenv("OPENAI_BASE_URL", "")
        return "openrouter.ai" in base_url

    @staticmethod
    def _openrouter_extra_body() -> dict[str, Any]:
        extra: dict[str, Any] = {}
        raw_extra = os.getenv("OPENAI_EXTRA_BODY", "").strip()
        if raw_extra:
            try:
                extra.update(json.loads(raw_extra))
            except Exception as exc:
                logger.warning("Ignoring invalid OPENAI_EXTRA_BODY JSON: %s", exc)

        reasoning: dict[str, Any] = {}
        reasoning_max = os.getenv("OPENROUTER_REASONING_MAX_TOKENS", "").strip()
        reasoning_effort = os.getenv("OPENROUTER_REASONING_EFFORT", "").strip()
        reasoning_exclude = os.getenv("OPENROUTER_REASONING_EXCLUDE", "").strip().lower()

        if reasoning_max:
            try:
                reasoning["max_tokens"] = int(reasoning_max)
            except ValueError:
                logger.warning("Ignoring invalid OPENROUTER_REASONING_MAX_TOKENS=%r", reasoning_max)
        if reasoning_effort:
            reasoning["effort"] = reasoning_effort
        if reasoning_exclude in {"1", "true", "yes"}:
            reasoning["exclude"] = True
        elif reasoning_exclude in {"0", "false", "no"}:
            reasoning["exclude"] = False

        if reasoning:
            extra["reasoning"] = reasoning
        return extra

    @classmethod
    def _build_extra_body(cls, model: str) -> dict[str, Any]:
        """Combine global OpenRouter reasoning controls with per-model overrides.

        Model-level overrides from ``_reasoning_extra_body`` (e.g. the
        ``LLM_REASONING_DISABLED_MODELS`` list) win over the global
        ``OPENROUTER_REASONING_*`` settings.
        """
        extra = cls._openrouter_extra_body()
        override = _reasoning_extra_body(model)
        if override:
            merged = dict(extra.get("reasoning") or {})
            merged.update(override.get("reasoning") or {})
            extra["reasoning"] = merged
        return extra

    def chat_completions_create(self, params: ChatCompletionParams) -> ChatCompletionResponse:
        last_err: Exception | None = None
        resp = None
        for attempt in range(1, _LLM_RETRY_ATTEMPTS + 1):
            try:
                extra_body = self._build_extra_body(params.model)
                if self._should_stream(params):
                    resp = self._stream_chat_completion(params, extra_body=extra_body)
                else:
                    resp = self._client.chat.completions.create(
                        model=params.model,
                        messages=params.messages,
                        tools=params.tools,
                        max_tokens=params.max_tokens,
                        **({"extra_body": extra_body} if extra_body else {}),
                    )
                if resp is None or not getattr(resp, "choices", None):
                    raise RuntimeError(
                        f"empty response (choices={getattr(resp, 'choices', 'missing')})"
                    )
                break
            except Exception as e:
                last_err = e
                if attempt >= _LLM_RETRY_ATTEMPTS:
                    raise RuntimeError(
                        f"LLM call failed after {attempt} attempts: {e}"
                    ) from e
                sleep_s = _LLM_RETRY_BASE_SLEEP * (2 ** (attempt - 1))
                logger.warning(
                    "LLM attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt, _LLM_RETRY_ATTEMPTS, e, sleep_s,
                )
                time.sleep(sleep_s)

        assert resp is not None  # loop guarantees either resp set or raise
        choice = resp.choices[0]
        msg = choice.message

        tool_calls: list[ToolCall] = []
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments_json=tc.function.arguments,
                    )
                )

        # Opt-in measured-token metering (no-op unless TOKEN_METER_LOG set).
        # ``max_tokens`` doubles as a phase proxy (8000=agent loop,
        # 2000=reflection, 4000=evolution) for post-hoc bucketing.
        token_meter.record(resp, model=params.model, max_tokens=params.max_tokens)

        return ChatCompletionResponse(
            message=AssistantMessage(content=msg.content or "", tool_calls=tool_calls),
            finish_reason=getattr(choice, "finish_reason", None),
            raw=resp,
        )

    def _stream_chat_completion(
        self,
        params: ChatCompletionParams,
        *,
        extra_body: dict[str, Any] | None = None,
    ) -> Any:
        """Stream OpenAI-compatible responses and reassemble text content.

        This is mainly useful for OpenRouter reasoning models whose non-stream
        message.content can be empty while streamed delta.content contains the
        visible answer.
        """
        if extra_body is None:
            extra_body = self._build_extra_body(params.model)
        stream = self._client.chat.completions.create(
            model=params.model,
            messages=params.messages,
            tools=params.tools,
            max_tokens=params.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            **({"extra_body": extra_body} if extra_body else {}),
        )
        content_parts: list[str] = []
        finish_reason: str | None = None
        usage: Any = None
        raw_chunks: list[Any] = []
        for chunk in stream:
            raw_chunks.append(chunk)
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None) if delta is not None else None
            if content:
                content_parts.append(content)

        message = type(
            "_StreamMessage",
            (),
            {"content": "".join(content_parts), "tool_calls": None},
        )()
        choice = type(
            "_StreamChoice",
            (),
            {"message": message, "finish_reason": finish_reason},
        )()
        return type(
            "_StreamResponse",
            (),
            {"choices": [choice], "usage": usage, "raw_chunks": raw_chunks},
        )()


class AnthropicProvider(BaseLLMProvider):
    name = "anthropic"

    def __init__(self):
        try:
            from anthropic import Anthropic  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "AnthropicProvider requires the `anthropic` package. "
                "Install it with: pip install anthropic"
            ) from e

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY for AnthropicProvider")

        self._client = Anthropic(api_key=api_key)

    @staticmethod
    def _convert_tools_openai_to_anthropic(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        out: list[dict[str, Any]] = []
        for t in tools:
            fn = (t or {}).get("function") or {}
            if (t or {}).get("type") != "function" or not fn:
                continue
            out.append(
                {
                    "name": fn.get("name"),
                    "description": fn.get("description") or "",
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return out or None

    @staticmethod
    def _convert_messages_openai_to_anthropic(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """Convert OpenAI-style message list (incl tool_calls + tool results) to Anthropic Messages API."""
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []

        for m in messages:
            role = m.get("role")
            if role == "system":
                system_parts.append(m.get("content") or "")
                continue

            if role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id"),
                                "content": m.get("content") or "",
                            }
                        ],
                    }
                )
                continue

            if role not in {"user", "assistant"}:
                continue

            content_blocks: list[dict[str, Any]] = []
            text = m.get("content") or ""
            if text:
                content_blocks.append({"type": "text", "text": text})

            if role == "assistant" and m.get("tool_calls"):
                for tc in m.get("tool_calls") or []:
                    fn = (tc or {}).get("function") or {}
                    args_json = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(args_json) if isinstance(args_json, str) else (args_json or {})
                    except Exception:
                        args = {}
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.get("id"),
                            "name": fn.get("name"),
                            "input": args,
                        }
                    )

            out.append({"role": role, "content": content_blocks or [{"type": "text", "text": ""}]})

        return "\n".join([x for x in system_parts if x]).strip(), out

    def chat_completions_create(self, params: ChatCompletionParams) -> ChatCompletionResponse:
        system, msgs = self._convert_messages_openai_to_anthropic(params.messages)
        tools = self._convert_tools_openai_to_anthropic(params.tools)

        resp = self._client.messages.create(
            model=params.model,
            system=system or None,
            messages=msgs,
            tools=tools,
            max_tokens=params.max_tokens,
        )

        content_text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in (resp.content or []):
            btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
            if btype == "text":
                txt = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else "")
                if txt:
                    content_text_parts.append(txt)
            elif btype == "tool_use":
                tid = getattr(block, "id", None) or (block.get("id") if isinstance(block, dict) else "")
                name = getattr(block, "name", None) or (block.get("name") if isinstance(block, dict) else "")
                inp = getattr(block, "input", None) or (block.get("input") if isinstance(block, dict) else {})
                tool_calls.append(ToolCall(id=str(tid), name=str(name), arguments_json=json.dumps(inp, ensure_ascii=False)))

        stop_reason = getattr(resp, "stop_reason", None)
        finish_reason = "tool_calls" if tool_calls else str(stop_reason) if stop_reason else None

        return ChatCompletionResponse(
            message=AssistantMessage(content="\n".join(content_text_parts).strip(), tool_calls=tool_calls),
            finish_reason=finish_reason,
            raw=resp,
        )


class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def __init__(self):
        try:
            from google import genai  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "GeminiProvider requires the `google-genai` package. "
                "Install it with: pip install google-genai"
            ) from e

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) for GeminiProvider")

        self._genai = genai
        self._client = genai.Client(api_key=api_key)

    @staticmethod
    def _convert_tools_openai_to_gemini(genai_mod: Any, tools: list[dict[str, Any]] | None) -> list[Any] | None:
        if not tools:
            return None
        decls: list[Any] = []
        for t in tools:
            fn = (t or {}).get("function") or {}
            if (t or {}).get("type") != "function" or not fn:
                continue
            decls.append(
                genai_mod.types.FunctionDeclaration(
                    name=fn.get("name"),
                    description=fn.get("description") or "",
                    parameters=fn.get("parameters") or {"type": "object", "properties": {}},
                )
            )
        if not decls:
            return None
        return [genai_mod.types.Tool(function_declarations=decls)]

    @staticmethod
    def _convert_messages_openai_to_gemini(genai_mod: Any, messages: list[dict[str, Any]]) -> list[Any]:
        """Convert OpenAI-style messages to google-genai `Content` list (incl tool calls/results)."""
        # Build a lookup so tool result messages can reference the correct function name.
        tool_id_to_name: dict[str, str] = {}
        for m in messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m.get("tool_calls") or []:
                    fn = (tc or {}).get("function") or {}
                    tid = tc.get("id")
                    name = fn.get("name")
                    if tid and name:
                        tool_id_to_name[str(tid)] = str(name)

        contents: list[Any] = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                # google-genai supports system instruction via config; keep it as a normal user prefix if present.
                # We'll instead attach system as first content in user role to preserve behavior.
                text = m.get("content") or ""
                if text:
                    contents.append(genai_mod.types.Content(role="user", parts=[genai_mod.types.Part(text=text)]))
                continue

            if role == "tool":
                fn_name = tool_id_to_name.get(str(m.get("tool_call_id") or ""), "unknown_tool")
                contents.append(
                    genai_mod.types.Content(
                        role="user",
                        parts=[
                            genai_mod.types.Part(
                                function_response=genai_mod.types.FunctionResponse(
                                    name=fn_name,
                                    response={
                                        "tool_call_id": m.get("tool_call_id"),
                                        "content": m.get("content") or "",
                                    },
                                )
                            )
                        ],
                    )
                )
                continue

            if role == "user":
                contents.append(genai_mod.types.Content(role="user", parts=[genai_mod.types.Part(text=m.get("content") or "")]))
                continue

            if role == "assistant":
                parts: list[Any] = []
                txt = m.get("content") or ""
                if txt:
                    parts.append(genai_mod.types.Part(text=txt))

                # Represent assistant tool calls as function_call parts.
                for tc in m.get("tool_calls") or []:
                    fn = (tc or {}).get("function") or {}
                    args_json = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(args_json) if isinstance(args_json, str) else (args_json or {})
                    except Exception:
                        args = {}
                    parts.append(
                        genai_mod.types.Part(
                            function_call=genai_mod.types.FunctionCall(
                                name=fn.get("name"),
                                args=args,
                            )
                        )
                    )

                contents.append(genai_mod.types.Content(role="model", parts=parts or [genai_mod.types.Part(text="")]))
                continue

        return contents

    def chat_completions_create(self, params: ChatCompletionParams) -> ChatCompletionResponse:
        tools = self._convert_tools_openai_to_gemini(self._genai, params.tools)
        contents = self._convert_messages_openai_to_gemini(self._genai, params.messages)

        resp = self._client.models.generate_content(
            model=params.model,
            contents=contents,
            config=self._genai.types.GenerateContentConfig(
                tools=tools,
                max_output_tokens=params.max_tokens,
            ),
        )

        # google-genai: response.candidates[0].content.parts may contain text and function_call
        candidate = (resp.candidates or [None])[0]
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        parts = parts or []

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for p in parts:
            fc = getattr(p, "function_call", None)
            txt = getattr(p, "text", None)
            if txt:
                text_parts.append(txt)
            if fc is not None:
                name = getattr(fc, "name", "")
                args = getattr(fc, "args", {}) or {}
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{len(tool_calls)}",
                        name=str(name),
                        arguments_json=json.dumps(args, ensure_ascii=False),
                    )
                )

        finish_reason = "tool_calls" if tool_calls else None
        return ChatCompletionResponse(
            message=AssistantMessage(content="\n".join(text_parts).strip(), tool_calls=tool_calls),
            finish_reason=finish_reason,
            raw=resp,
        )


ProviderName = Literal["openai", "anthropic", "gemini"]


def get_llm_provider(provider: str | None = None) -> BaseLLMProvider:
    """Factory: select provider by env var `LLM_PROVIDER` (default: openai)."""

    name = (provider or os.getenv("LLM_PROVIDER") or "openai").strip().lower()
    if name == "openai":
        return OpenAIProvider()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "gemini":
        return GeminiProvider()
    raise ValueError(f"Unknown LLM_PROVIDER='{name}'. Expected one of: openai|anthropic|gemini")


__all__ = [
    "ToolCall",
    "AssistantMessage",
    "ChatCompletionResponse",
    "ChatCompletionParams",
    "BaseLLMProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "get_llm_provider",
]
