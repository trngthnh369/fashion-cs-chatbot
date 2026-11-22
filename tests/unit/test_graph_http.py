"""The Send API client against the documented request and response shapes.

No network: every response comes from ``httpx2.MockTransport``. The shapes and
codes are the ones recorded in ``docs/library-notes.md`` ("Meta Messenger
Platform").
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from fashioncs.channels.graph import GraphNotSent, GraphRejected, GraphUnknown
from fashioncs.channels.graph_http import HttpGraph

TOKEN = SecretStr("page-token-for-tests")
VERSION = "v27.0"


def _graph(handler: Callable[..., Any], timeout: float = 5.0) -> HttpGraph:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return HttpGraph(client, VERSION, timeout)


def _seen(into: list[httpx2.Request]) -> Callable[[httpx2.Request], httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        into.append(request)
        return httpx2.Response(
            200, json={"recipient_id": "psid-1", "message_id": "m_platform_1"}
        )

    return handler


async def test_a_reply_is_the_documented_request_and_returns_the_message_id() -> None:
    seen: list[httpx2.Request] = []

    mid = await _graph(_seen(seen)).send_text(
        "page-1", TOKEN, "psid-1", "Dạ shop còn size M ạ", "cv-1-4"
    )

    assert mid == "m_platform_1"
    (request,) = seen
    assert request.method == "POST"
    assert str(request.url) == "https://graph.facebook.com/v27.0/page-1/messages"
    assert request.headers["Authorization"] == f"Bearer {TOKEN.get_secret_value()}"
    assert TOKEN.get_secret_value() not in str(request.url)  # never in the URL
    assert json.loads(request.content) == {
        "recipient": {"id": "psid-1"},
        "messaging_type": "RESPONSE",
        "message": {"text": "Dạ shop còn size M ạ", "metadata": "cv-1-4"},
    }


async def test_a_sender_action_is_a_request_of_its_own() -> None:
    seen: list[httpx2.Request] = []

    await _graph(_seen(seen)).send_action("page-1", TOKEN, "psid-1", "typing_on")

    (request,) = seen
    assert json.loads(request.content) == {
        "recipient": {"id": "psid-1"},
        "sender_action": "typing_on",
    }


async def test_an_unknown_sender_action_is_refused_before_any_request() -> None:
    seen: list[httpx2.Request] = []

    with pytest.raises(ValueError, match="unknown sender action"):
        await _graph(_seen(seen)).send_action("page-1", TOKEN, "psid-1", "wave")

    assert seen == []


def _error(code: int, subcode: int | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {
        "message": "Lan, 0912345678 cannot be reached",  # never kept
        "type": "OAuthException",
        "code": code,
    }
    if subcode is not None:
        error["error_subcode"] = subcode
    return {"error": error}


USAGE = {"page-1": [{"type": "messenger", "estimated_time_to_regain_access": 5}]}


@pytest.mark.parametrize(
    ("status", "body", "headers", "expected", "code"),
    [
        (400, _error(10, 2018278), {}, GraphRejected, "graph_10_2018278"),
        (400, _error(551, 1545041), {}, GraphRejected, "graph_551_1545041"),
        (400, _error(100), {}, GraphRejected, "graph_100"),
        (400, _error(190), {}, GraphRejected, "graph_190"),
        (403, _error(200), {}, GraphRejected, "graph_200"),
        (500, _error(2), {}, GraphNotSent, "graph_2"),
        (400, _error(4), {}, GraphNotSent, "graph_4"),
        (
            400,
            _error(613, 2534040),
            {"X-Business-Use-Case-Usage": json.dumps(USAGE)},
            GraphNotSent,
            "graph_613_2534040",
        ),
        (400, _error(80006), {}, GraphNotSent, "graph_80006"),
        (500, None, {}, GraphUnknown, "http_500"),
        (502, "<html>bad gateway</html>", {}, GraphUnknown, "http_502"),
    ],
)
async def test_each_documented_error_maps_to_what_the_outbox_does(
    status: int, body: Any, headers: dict[str, str], expected: type, code: str
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if isinstance(body, str):
            return httpx2.Response(status, text=body, headers=headers)
        if body is None:
            return httpx2.Response(status, headers=headers)
        return httpx2.Response(status, json=body, headers=headers)

    with pytest.raises(expected) as caught:
        await _graph(handler).send_text("page-1", TOKEN, "psid-1", "x", "cv-1-1")

    assert caught.value.code == code
    assert "0912345678" not in str(caught.value)  # the platform's text is dropped


async def test_a_rate_limit_carries_the_platforms_own_wait() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        headers = {"X-Business-Use-Case-Usage": json.dumps(USAGE)}
        return httpx2.Response(400, json=_error(613, 2534040), headers=headers)

    with pytest.raises(GraphNotSent) as caught:
        await _graph(handler).send_text("page-1", TOKEN, "psid-1", "x", "cv-1-1")

    assert caught.value.retry_after == timedelta(minutes=5)


@pytest.mark.parametrize(
    ("raised", "expected", "code"),
    [
        (httpx2.ConnectError("refused"), GraphNotSent, "connect"),
        (httpx2.ConnectTimeout("slow dns"), GraphNotSent, "connect"),
        (httpx2.ReadTimeout("no answer"), GraphUnknown, "timeout"),
        (httpx2.RemoteProtocolError("cut"), GraphUnknown, "transport"),
    ],
)
async def test_a_transport_failure_is_told_apart_by_whether_it_left(
    raised: Exception, expected: type, code: str
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise raised

    with pytest.raises(expected) as caught:
        await _graph(handler).send_text("page-1", TOKEN, "psid-1", "x", "cv-1-1")

    assert caught.value.code == code


@pytest.mark.parametrize("answer", [{}, {"message_id": ""}, [1, 2]])
async def test_a_success_without_a_message_id_is_an_unknown_result(
    answer: Any,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=answer)

    with pytest.raises(GraphUnknown):
        await _graph(handler).send_text("page-1", TOKEN, "psid-1", "x", "cv-1-1")


async def test_a_request_is_bounded_as_a_whole_not_per_phase() -> None:
    async def trickle(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(1)  # no single phase need time out for this
        return httpx2.Response(200, json={"message_id": "m_late"})

    with pytest.raises(GraphUnknown) as caught:  # it may have left: never resent
        await _graph(trickle, timeout=0.05).send_text(
            "page-1", TOKEN, "psid-1", "x", "cv-1-1"
        )

    assert caught.value.code == "timeout"


@pytest.mark.parametrize(
    "usage",
    [
        "[]",  # valid JSON, not a mapping
        json.dumps({"page-1": [{"estimated_time_to_regain_access": True}]}),
        json.dumps({"page-1": [{"estimated_time_to_regain_access": 10**12}]}),
        '{"page-1": [{"estimated_time_to_regain_access": Infinity}]}',
    ],
)
async def test_an_odd_usage_header_still_retries_with_our_own_wait(usage: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        headers = {"X-Business-Use-Case-Usage": usage}
        return httpx2.Response(400, json=_error(613, 2534040), headers=headers)

    with pytest.raises(GraphNotSent) as caught:
        await _graph(handler).send_text("page-1", TOKEN, "psid-1", "x", "cv-1-1")

    assert caught.value.retry_after is None  # the sender's own retry applies


async def test_a_boolean_code_is_no_error_number() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"error": {"code": True}})

    with pytest.raises(GraphRejected) as caught:
        await _graph(handler).send_text("page-1", TOKEN, "psid-1", "x", "cv-1-1")

    assert caught.value.code == "graph_error"


def test_the_real_client_ignores_the_environment_and_never_follows_redirects() -> None:
    from fashioncs.config import Settings
    from fashioncs.production import build_http_graph

    graph = build_http_graph(Settings(_env_file=None, graph_timeout_seconds=7.5))

    assert graph.client.trust_env is False  # no proxy from the environment
    assert graph.client.follow_redirects is False
    assert (graph.version, graph.timeout) == ("v27.0", 7.5)
