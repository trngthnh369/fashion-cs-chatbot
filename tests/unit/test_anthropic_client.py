"""Adapter tests over a stubbed transport: no network, no real key."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal

import httpx2
import pytest
from pydantic import BaseModel, SecretStr

from fashioncs.config import Settings
from fashioncs.llm.anthropic_client import (
    AmbientHeadersError,
    AnthropicLLM,
    MissingApiKeyError,
)
from fashioncs.llm.port import (
    LLMBadRequest,
    LLMError,
    LLMInvalidOutput,
    LLMOverloaded,
    LLMRateLimited,
    LLMRefused,
    LLMRequest,
    LLMTimeout,
    LLMTruncated,
    LLMUnavailable,
    Message,
    Tier,
    ToolCall,
    ToolOutcome,
    ToolSpec,
    ToolStep,
)

TEST_KEY = "test-key-not-real"


class Intent(BaseModel):
    intent: Literal["order_status", "other"]
    note: str | None = None


def _settings(max_retries: int = 0, workspace_id: str | None = None) -> Settings:
    # max_retries=0 by default so error tests skip SDK backoff.
    return Settings(
        _env_file=None,
        anthropic_api_key=SecretStr(TEST_KEY),
        llm_max_retries=max_retries,
        anthropic_workspace_id=workspace_id,
    )


def _request(tier: Tier = Tier.FAST, timeout_s: float = 5.0) -> LLMRequest:
    return LLMRequest(
        system="STABLE SYSTEM PROMPT",
        messages=(Message(role="user", content="xin chào"),),
        tier=tier,
        effort="low",
        max_tokens=256,
        timeout_s=timeout_s,
    )


def _message(
    text: str,
    *,
    stop: str = "end_turn",
    stop_details: dict[str, Any] | None = None,
    model: str = "claude-haiku-5-5",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}] if text else [],
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 600,
        },
    }
    if stop_details is not None:
        body["stop_details"] = stop_details
    return body


class Recorder:
    def __init__(
        self,
        respond: Callable[[httpx2.Request], httpx2.Response]
        | Callable[[httpx2.Request], Awaitable[httpx2.Response]],
    ) -> None:
        self.respond = respond
        self.requests: list[httpx2.Request] = []

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        result = self.respond(request)
        if isinstance(result, httpx2.Response):
            return result
        return await result

    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)  # type: ignore[no-any-return]


HTTP_CLIENTS: list[httpx2.AsyncClient] = []


@pytest.fixture(autouse=True)
async def _close_http_clients() -> AsyncIterator[None]:
    yield
    while HTTP_CLIENTS:
        await HTTP_CLIENTS.pop().aclose()


def _client(
    recorder: Recorder, *, max_retries: int = 0, workspace_id: str | None = None
) -> AnthropicLLM:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(recorder))
    HTTP_CLIENTS.append(http)
    return AnthropicLLM(_settings(max_retries, workspace_id), http_client=http)


def _json_response(status: int, body: dict[str, Any]) -> Recorder:
    return Recorder(lambda _req: httpx2.Response(status, json=body))


def _error(status: int, error_type: str) -> Recorder:
    return _json_response(
        status, {"type": "error", "error": {"type": error_type, "message": "m"}}
    )


def test_adapter_refuses_to_build_without_key(settings: Settings) -> None:
    with pytest.raises(MissingApiKeyError):
        AnthropicLLM(settings)


async def test_structured_request_body_caches_system_and_sets_schema() -> None:
    recorder = _json_response(200, _message('{"intent": "order_status"}'))

    result = await _client(recorder).structured(_request(), Intent)

    body = recorder.body()
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 256
    assert body["system"] == [
        {
            "type": "text",
            "text": "STABLE SYSTEM PROMPT",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert body["output_config"]["effort"] == "low"
    output_format = body["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    assert output_format["schema"]["additionalProperties"] is False
    assert set(output_format["schema"]["required"]) == {"intent"}
    for forbidden in ("temperature", "top_p", "top_k"):
        assert forbidden not in body
    assert result.content == Intent(intent="order_status")
    assert result.usage.cache_read_tokens == 600
    assert result.usage.input_tokens == 11
    assert result.usage.model == "claude-haiku-5-5"


async def test_key_is_sent_only_in_the_auth_header() -> None:
    recorder = _json_response(200, _message('{"intent": "other"}'))

    await _client(recorder).structured(_request(), Intent)

    request = recorder.requests[-1]
    assert TEST_KEY in request.headers.get("authorization", "") + request.headers.get(
        "x-api-key", ""
    )
    assert TEST_KEY not in request.content.decode()
    assert request.url.host == "api.anthropic.com"


async def test_workspace_id_is_sent_as_header_on_every_call_when_set() -> None:
    recorder = _json_response(200, _message('{"intent": "other"}'))
    llm = _client(recorder, workspace_id="wrkspc_test_01")

    await llm.structured(_request(), Intent)
    await llm.text(_request())

    assert len(recorder.requests) == 2
    for request in recorder.requests:
        assert request.headers.get("anthropic-workspace-id") == "wrkspc_test_01"
        assert "wrkspc_test_01" not in request.content.decode()


async def test_workspace_header_is_absent_when_not_set() -> None:
    recorder = _json_response(200, _message('{"intent": "other"}'))

    await _client(recorder).structured(_request(), Intent)

    assert "anthropic-workspace-id" not in recorder.requests[-1].headers


def test_adapter_refuses_ambient_custom_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The SDK would merge these into every request, e.g. another workspace id.
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "anthropic-workspace-id: other")

    with pytest.raises(AmbientHeadersError):
        AnthropicLLM(_settings())


async def test_strong_tier_uses_strong_model() -> None:
    recorder = _json_response(200, _message("Dạ."))

    result = await _client(recorder).text(_request(Tier.STRONG))

    assert recorder.body()["model"] == "claude-sonnet-5-5"
    assert "output_config" in recorder.body()
    assert "format" not in recorder.body()["output_config"]
    assert result.content == "Dạ."


@pytest.mark.parametrize(
    ("recorder", "expected"),
    [
        (_error(429, "rate_limit_error"), LLMRateLimited),
        (_error(529, "overloaded_error"), LLMOverloaded),
        (_error(500, "api_error"), LLMOverloaded),
        (_error(503, "api_error"), LLMOverloaded),
        (_error(408, "timeout_error"), LLMTimeout),
        (_error(400, "invalid_request_error"), LLMBadRequest),
        (_error(401, "authentication_error"), LLMBadRequest),
        (_error(404, "not_found_error"), LLMBadRequest),
    ],
)
async def test_status_errors_map_to_typed_errors(
    recorder: Recorder, expected: type[LLMError]
) -> None:
    with pytest.raises(expected) as info:
        await _client(recorder).structured(_request(), Intent)

    assert TEST_KEY not in str(info.value)


async def test_timeout_maps_to_llm_timeout() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(LLMTimeout) as info:
        await _client(Recorder(respond)).text(_request())
    assert info.value.retryable


async def test_connection_error_maps_to_unavailable() -> None:
    def respond(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("down", request=request)

    with pytest.raises(LLMUnavailable):
        await _client(Recorder(respond)).text(_request())


async def test_refusal_stop_reason_raises_refused_not_invalid_output() -> None:
    recorder = _json_response(
        200,
        _message(
            "",
            stop="refusal",
            stop_details={"type": "refusal", "category": "cyber", "explanation": None},
        ),
    )

    with pytest.raises(LLMRefused, match="cyber") as info:
        await _client(recorder).structured(_request(), Intent)
    assert not info.value.retryable


async def test_max_tokens_stop_reason_raises_truncated() -> None:
    recorder = _json_response(200, _message('{"intent": "ord', stop="max_tokens"))

    with pytest.raises(LLMTruncated):
        await _client(recorder).structured(_request(), Intent)


@pytest.mark.parametrize("text", ["not json", '{"intent": "unknown"}', ""])
async def test_invalid_structured_output_raises(text: str) -> None:
    recorder = _json_response(200, _message(text))

    with pytest.raises(LLMInvalidOutput):
        await _client(recorder).structured(_request(), Intent)


async def test_timeout_is_a_total_deadline_across_sdk_retries() -> None:
    async def respond(_request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0.2)
        return httpx2.Response(
            529, json={"type": "error", "error": {"type": "overloaded_error"}}
        )

    llm = _client(Recorder(respond), max_retries=3)
    started = time.monotonic()

    with pytest.raises(LLMTimeout, match="deadline"):
        await llm.text(_request(timeout_s=0.5))

    assert time.monotonic() - started < 1.5


async def test_ambient_anthropic_credentials_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "ambient-token-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-key-value")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ambient.example.test")
    recorder = _json_response(200, _message("Dạ."))

    await _client(recorder).text(_request())

    request = recorder.requests[-1]
    headers = " ".join(f"{k}={v}" for k, v in request.headers.items())
    assert "ambient" not in headers
    assert TEST_KEY in headers
    assert request.url.host == "api.anthropic.com"


async def test_usage_model_is_the_requested_id_even_for_a_dated_snapshot() -> None:
    recorder = _json_response(
        200, _message('{"intent": "other"}', model="claude-haiku-5-5-20261101")
    )

    result = await _client(recorder).structured(_request(), Intent)

    assert result.usage.model == "claude-haiku-5-5"


@pytest.mark.parametrize(
    "stop", ["pause_turn", "tool_use", "model_context_window_exceeded"]
)
async def test_incomplete_stop_reasons_are_not_returned_as_answers(stop: str) -> None:
    recorder = _json_response(200, _message("partial", stop=stop))

    with pytest.raises(LLMInvalidOutput, match=stop):
        await _client(recorder).text(_request())


async def test_bad_request_detail_is_masked_and_truncated() -> None:
    detail = "khách gọi 0100123456 " + "x" * 500
    recorder = _json_response(
        400,
        {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": detail},
        },
    )

    with pytest.raises(LLMBadRequest) as info:
        await _client(recorder).text(_request())

    assert "0100123456" not in str(info.value)
    assert len(str(info.value)) < 300


async def test_aclose_closes_the_sdk_client() -> None:
    llm = AnthropicLLM(_settings())

    await llm.aclose()

    assert llm._client.is_closed()


# --- tool steps (mocked transport; the live request shape is an open criterion) ----


class SearchArgs(BaseModel):
    query: str


SEARCH = ToolSpec("search_products", "Search the catalog.", SearchArgs)
TOOL_REQUEST = LLMRequest(system="S", messages=(Message("user", "có áo khoác không"),))
CALL = ToolCall("toolu_1", "search_products", {"query": "áo khoác"})


def _tool_use_message(*, stop: str = "tool_use") -> dict[str, Any]:
    body = _message("", stop=stop)
    body["content"] = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "search_products",
            "input": {"query": "áo khoác"},
        },
    ]
    return body


async def test_the_adapter_sends_tools_and_maps_tool_use_blocks() -> None:
    recorder = Recorder(lambda _req: httpx2.Response(200, json=_tool_use_message()))
    llm = _client(recorder)

    result = await llm.tool_step(TOOL_REQUEST, (SEARCH,))

    body = recorder.body()
    assert [t["name"] for t in body["tools"]] == ["search_products"]
    assert body["tools"][0]["input_schema"]["properties"] == {
        "query": {"title": "Query", "type": "string"}
    }
    assert "tool_choice" not in body
    assert result.content.calls == (CALL,)
    assert [b["type"] for b in result.content.replay] == ["thinking", "tool_use"]


async def test_the_adapter_replays_the_turn_unchanged_then_the_results() -> None:
    recorder = Recorder(lambda _req: httpx2.Response(200, json=_message("")))
    llm = _client(recorder)
    first = Recorder(lambda _req: httpx2.Response(200, json=_tool_use_message()))
    turn = (await _client(first).tool_step(TOOL_REQUEST, (SEARCH,))).content
    step = ToolStep(turn=turn, outcomes=(ToolOutcome("toolu_1", "[]", True),))

    done = await llm.tool_step(TOOL_REQUEST, (SEARCH,), (step,))

    messages = recorder.body()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [b["type"] for b in messages[1]["content"]] == ["thinking", "tool_use"]
    assert messages[1]["content"][0]["signature"] == "sig"
    assert messages[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "[]",
            "is_error": True,
        }
    ]
    assert done.content.calls == ()


async def test_the_adapter_refuses_a_tool_use_stop_without_a_call() -> None:
    body = _message("ok", stop="tool_use")
    llm = _client(Recorder(lambda _req: httpx2.Response(200, json=body)))

    with pytest.raises(LLMInvalidOutput):
        await llm.tool_step(TOOL_REQUEST, (SEARCH,))


async def test_a_refused_tool_turn_raises_refused() -> None:
    body = _message("", stop="refusal", stop_details={"type": "refusal"})
    llm = _client(Recorder(lambda _req: httpx2.Response(200, json=body)))

    with pytest.raises(LLMRefused):
        await llm.tool_step(TOOL_REQUEST, (SEARCH,))


async def test_plain_calls_still_refuse_a_tool_use_stop() -> None:
    llm = _client(Recorder(lambda _req: httpx2.Response(200, json=_tool_use_message())))

    with pytest.raises(LLMInvalidOutput):
        await llm.text(TOOL_REQUEST)
