"""Anthropic adapter for the ``LLMClient`` port.

Verified against the installed SDK (anthropic 2.10, httpx2 transport, API version
2026-10-21), see ``docs/code-standards.md``:

- ``messages.create`` with ``output_config={"format": ..., "effort": ...}``; the schema
  goes through the SDK's public ``transform_schema`` (the same normalisation
  ``messages.parse`` applies). ``parse`` itself is not used because it raises a bare
  pydantic error before ``stop_reason`` can be read, which would hide refusals and
  truncation behind "invalid output".
- ``APITimeoutError`` subclasses ``APIConnectionError`` and ``OverloadedError`` (529)
  subclasses ``InternalServerError``, so the except order below matters.
- ``timeout=`` on the SDK call bounds one attempt only; ``asyncio.timeout`` around the
  call makes ``LLMRequest.timeout_s`` a total deadline, SDK retries included.
- Tool loops (``tool_step``): client tools go in ``tools`` with their JSON schema;
  each finished step is sent back as the assistant's own content blocks (thinking
  included, unchanged) followed by one user message with every ``tool_result``;
  ``stop_reason`` is ``tool_use`` while calls are pending. Forced ``tool_choice``
  is rejected by current models, so the default ``auto`` is used. Combining
  ``tools`` with ``output_config.format`` is not relied on: the loop's final answer
  is a separate ``structured`` call.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Mapping
from typing import Any, cast

import anthropic
import httpx2
import structlog
from anthropic.types import (
    AssistantMessageParam,
    JSONOutputFormatParam,
    MessageParam,
    OutputConfigParam,
    TextBlockParam,
    ToolParam,
    UserMessageParam,
)
from anthropic.types import Message as ApiMessage
from pydantic import BaseModel, TypeAdapter, ValidationError

from fashioncs.config import Settings
from fashioncs.llm.port import (
    LLMBadRequest,
    LLMError,
    LLMInvalidOutput,
    LLMOverloaded,
    LLMRateLimited,
    LLMRefused,
    LLMRequest,
    LLMResult,
    LLMTimeout,
    LLMTruncated,
    LLMUnavailable,
    Message,
    Tier,
    ToolCall,
    ToolSpec,
    ToolStep,
    ToolTurn,
    Usage,
)
from fashioncs.obs.logging import mask_phones

log = structlog.get_logger(__name__)

HTTP_REQUEST_TIMEOUT = 408
WORKSPACE_HEADER = "anthropic-workspace-id"
# The SDK merges this ambient variable into every request's headers, which could
# send another workspace (or anything else); the adapter refuses to run with it.
AMBIENT_HEADERS_ENV = "ANTHROPIC_CUSTOM_HEADERS"
# Provider error text can echo request fragments (customer text): keep it short.
MAX_ERROR_DETAIL_CHARS = 200
# A reply ends cleanly only on these; anything else is not a complete answer.
COMPLETE_STOP_REASONS = frozenset({"end_turn", "stop_sequence"})
# In a tool loop, pending calls end the turn as well.
TOOL_STOP_REASONS = COMPLETE_STOP_REASONS | {"tool_use"}


class MissingApiKeyError(RuntimeError):
    """Raised when the adapter is built without an API key."""


class AmbientHeadersError(RuntimeError):
    """Raised when ``ANTHROPIC_CUSTOM_HEADERS`` is set in the environment."""


class AnthropicLLM:
    """``LLMClient`` backed by the Anthropic Messages API.

    An injected ``http_client`` stays owned by the caller; otherwise ``aclose``
    releases the SDK's own connection pool.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        if settings.anthropic_api_key is None:
            raise MissingApiKeyError(
                "FASHIONCS_ANTHROPIC_API_KEY is not set; use FakeLLM for keyless runs"
            )
        if os.environ.get(AMBIENT_HEADERS_ENV) is not None:
            raise AmbientHeadersError(
                f"{AMBIENT_HEADERS_ENV} is set; unset it (request headers come only"
                " from Settings, e.g. FASHIONCS_ANTHROPIC_WORKSPACE_ID)"
            )
        self._models = {
            Tier.FAST: settings.llm_fast_model,
            Tier.STRONG: settings.llm_strong_model,
        }
        # The key and base URL are passed explicitly so ambient ANTHROPIC_* variables
        # or CLI profiles can never change which account or endpoint is used.
        # A key not scoped to one workspace needs the workspace header on every call.
        headers = (
            {WORKSPACE_HEADER: settings.anthropic_workspace_id}
            if settings.anthropic_workspace_id is not None
            else None
        )
        self._client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            base_url=settings.anthropic_base_url,
            max_retries=settings.llm_max_retries,
            http_client=http_client,
            default_headers=headers,
        )

    def model_for(self, tier: Tier) -> str:
        """Return the model id configured for ``tier``."""
        return self._models[tier]

    async def aclose(self) -> None:
        await self._client.close()

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        output_format: JSONOutputFormatParam = {
            "type": "json_schema",
            "schema": anthropic.transform_schema(TypeAdapter(schema).json_schema()),
        }
        message, usage = await self._call(request, output_format)
        # With output_config.format the first text block is the JSON document.
        text = next((b.text for b in message.content if b.type == "text"), None)
        if text is None:
            raise LLMInvalidOutput(
                "no text block in structured response", model=usage.model
            )
        try:
            content = schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMInvalidOutput(
                f"structured output failed validation: {exc.error_count()} error(s)",
                model=usage.model,
            ) from exc
        return LLMResult(content=content, usage=usage, request_id=_request_id(message))

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        message, usage = await self._call(request, None)
        parts = [block.text for block in message.content if block.type == "text"]
        if not parts:
            raise LLMInvalidOutput("no text block in response", model=usage.model)
        return LLMResult(
            content="".join(parts), usage=usage, request_id=_request_id(message)
        )

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        if not tools:
            raise ValueError("tool_step needs at least one tool")
        message, usage = await self._call(
            request, None, tools=tools, steps=steps, complete=TOOL_STOP_REASONS
        )
        calls = tuple(
            ToolCall(call_id=block.id, name=block.name, arguments=dict(block.input))
            for block in message.content
            if block.type == "tool_use"
        )
        if message.stop_reason == "tool_use" and not calls:
            raise LLMInvalidOutput(
                "tool_use stop without a tool call", model=usage.model
            )
        replay = tuple(
            block.model_dump(mode="json", exclude_none=True)
            for block in message.content
        )
        return LLMResult(
            content=ToolTurn(calls=calls, replay=replay),
            usage=usage,
            request_id=_request_id(message),
        )

    async def _call(
        self,
        request: LLMRequest,
        output_format: JSONOutputFormatParam | None,
        *,
        tools: tuple[ToolSpec, ...] = (),
        steps: tuple[ToolStep, ...] = (),
        complete: frozenset[str] = COMPLETE_STOP_REASONS,
    ) -> tuple[ApiMessage, Usage]:
        model = self.model_for(request.tier)
        output_config: OutputConfigParam = {"effort": request.effort}
        if output_format is not None:
            output_config["format"] = output_format
        system: list[TextBlockParam] = [
            {
                "type": "text",
                "text": request.system,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        messages = [_message_param(m) for m in request.messages]
        for step in steps:
            messages += _step_params(step)
        extra: dict[str, Any] = (
            {"tools": [_tool_param(t) for t in tools]} if tools else {}
        )
        started = time.monotonic()
        try:
            async with asyncio.timeout(request.timeout_s):
                message = await self._client.messages.create(
                    model=model,
                    max_tokens=request.max_tokens,
                    system=system,
                    messages=messages,
                    output_config=output_config,
                    timeout=request.timeout_s,
                    **extra,
                )
        except TimeoutError as exc:
            raise LLMTimeout(
                f"no answer within the {request.timeout_s}s deadline", model=model
            ) from exc
        except anthropic.APIError as exc:
            raise _map_error(exc, model) from exc
        latency_ms = int((time.monotonic() - started) * 1000)
        # Usage.model is the requested id: it is the price-table key, while the
        # served id (possibly a dated snapshot) is only logged.
        usage = _usage(message, model, latency_ms)
        log.info(
            "llm.call",
            model=model,
            served_model=message.model,
            stop_reason=message.stop_reason,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            latency_ms=latency_ms,
            request_id=_request_id(message),
        )
        _check_stop_reason(message, request, model, complete)
        return message, usage


def _tool_param(spec: ToolSpec) -> ToolParam:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": cast(Any, spec.input_schema.model_json_schema()),
    }


def _step_params(step: ToolStep) -> list[MessageParam]:
    """The assistant turn as the provider sent it, then one user message of results."""
    blocks: list[Mapping[str, Any]] = list(step.turn.replay) or [
        {
            "type": "tool_use",
            "id": c.call_id,
            "name": c.name,
            "input": dict(c.arguments),
        }
        for c in step.turn.calls
    ]
    assistant: AssistantMessageParam = {
        "role": "assistant",
        "content": cast(Any, [dict(b) for b in blocks]),
    }
    results: UserMessageParam = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": o.call_id,
                "content": o.content,
                "is_error": o.is_error,
            }
            for o in step.outcomes
        ],
    }
    return [assistant, results]


def _check_stop_reason(
    message: ApiMessage,
    request: LLMRequest,
    model: str,
    complete: frozenset[str] = COMPLETE_STOP_REASONS,
) -> None:
    reason = message.stop_reason
    if reason == "refusal":
        category = getattr(message.stop_details, "category", None)
        raise LLMRefused(f"model declined (category={category})", model=model)
    if reason == "max_tokens":
        raise LLMTruncated(f"output hit max_tokens={request.max_tokens}", model=model)
    if reason not in complete:
        raise LLMInvalidOutput(
            f"incomplete response (stop_reason={reason})", model=model
        )


def _message_param(message: Message) -> MessageParam:
    if message.role == "user":
        user: UserMessageParam = {"role": "user", "content": message.content}
        return user
    assistant: AssistantMessageParam = {"role": "assistant", "content": message.content}
    return assistant


def _request_id(message: ApiMessage) -> str | None:
    # Public per the SDK docs despite the underscore; one place to fix on a rename.
    return message._request_id


def _usage(message: ApiMessage, model: str, latency_ms: int) -> Usage:
    u = message.usage
    return Usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=u.cache_read_input_tokens or 0,
        cache_write_tokens=u.cache_creation_input_tokens or 0,
        model=model,
        latency_ms=latency_ms,
    )


def _map_error(exc: anthropic.APIError, model: str) -> LLMError:
    """Translate an SDK error into the port's typed errors.

    Subclasses are checked before their parents (timeout before connection,
    the 5xx family before the generic status error).
    """
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMTimeout("request timed out", model=model)
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMUnavailable("could not reach the provider", model=model)
    if isinstance(exc, anthropic.RateLimitError):
        return LLMRateLimited("rate limited (429)", model=model)
    if isinstance(exc, anthropic.InternalServerError):
        return LLMOverloaded(
            f"provider error ({exc.status_code}, {_error_type(exc)})", model=model
        )
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code == HTTP_REQUEST_TIMEOUT:
            return LLMTimeout("provider returned 408", model=model)
        detail = mask_phones(exc.message)[:MAX_ERROR_DETAIL_CHARS]
        return LLMBadRequest(
            f"request rejected ({exc.status_code}, {_error_type(exc)}): {detail}",
            model=model,
        )
    return LLMUnavailable(f"unexpected SDK error: {type(exc).__name__}", model=model)


def _error_type(exc: anthropic.APIStatusError) -> str:
    body = exc.body
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("type", "unknown"))
    return "unknown"
