"""The Messenger Send API over HTTP (Phase 6, written against Meta's docs).

Every platform fact below is recorded with its source in ``docs/library-notes.md``
("Meta Messenger Platform"). Nothing here runs in tests against the network:
tests drive it through ``httpx2.MockTransport``, and ``FakeGraph`` stands in
everywhere else. Connecting a real page waits for the owner.

- A reply is ``POST /{version}/{page-id}/messages`` with ``recipient.id`` (the
  PSID), ``messaging_type: RESPONSE`` (inside the 24-hour window; nothing is
  sent outside it, the sender checks that first) and ``message.text`` with our
  outbound id as ``message.metadata``, which the echo carries back. Success
  answers ``recipient_id`` and ``message_id``.
- A sender action (``typing_on``) is a request of its own with only the
  recipient and ``sender_action``.
- The page token goes in an ``Authorization: Bearer`` header, never in the URL,
  so it cannot reach an access log; nothing here logs a URL, a body or a token.

Errors: the platform's ``error.code`` (and ``error_subcode``) decide what the
outbox does; the platform's message text is never kept.

- A request that never reached the platform (no connection), and the codes the
  docs say to retry later (temporary errors, rate limits), are ``GraphNotSent``;
  a rate limit carries the time the platform says access returns.
- Any other platform error (outside the window, person unavailable, a bad
  parameter, a token or permission error) is ``GraphRejected``: never retried.
- A request that may have reached it (a timeout after sending, a broken
  response, a server error without a platform error, a success without a
  message id) is ``GraphUnknown``: never sent again; the echo reconciles it.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import httpx2
import structlog
from pydantic import SecretStr

from fashioncs.channels.graph import GraphNotSent, GraphRejected, GraphUnknown

log = structlog.get_logger(__name__)

GRAPH_HOST = "https://graph.facebook.com"
# Codes the docs answer with "retry later": a temporary error (2) and the rate
# limits (4 application, 32 page, 613 Send API, 80006 Messenger business use).
RETRY_LATER = frozenset({2, 4, 32, 613, 80006})
RATE_LIMITS = frozenset({4, 32, 613, 80006})
USAGE_HEADER = "X-Business-Use-Case-Usage"
# Beyond a day the value is not a wait but noise (and timedelta would overflow).
MAX_REGAIN_MINUTES = 24 * 60
SENDER_ACTIONS = frozenset({"typing_on", "typing_off", "mark_seen"})


def _number(value: Any) -> int | None:
    """A platform error number (``bool`` is an ``int`` in Python: not one)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _code(error: dict[str, Any]) -> str:
    """A short token for the outbox: ``graph_<code>[_<subcode>]``."""
    code, sub = _number(error.get("code")), _number(error.get("error_subcode"))
    token = f"graph_{code}" if code is not None else "graph_error"
    return f"{token}_{sub}" if sub is not None else token


def _regain(headers: httpx2.Headers) -> timedelta | None:
    """The platform's ``estimated_time_to_regain_access`` (minutes), if any.

    The value is the platform's: anything odd (not a mapping, not a finite
    positive number) is ignored. The sender caps what is left.
    """
    raw = headers.get(USAGE_HEADER)
    if not raw:
        return None
    try:
        usage = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(usage, dict):
        return None
    minutes = [
        entry.get("estimated_time_to_regain_access")
        for entries in usage.values()
        if isinstance(entries, list)
        for entry in entries
        if isinstance(entry, dict)
    ]
    found = [
        float(m)
        for m in minutes
        if isinstance(m, int | float)
        and not isinstance(m, bool)
        and math.isfinite(m)
        and 0 < m <= MAX_REGAIN_MINUTES
    ]
    return timedelta(minutes=max(found)) if found else None


def classify(response: httpx2.Response) -> GraphNotSent | GraphRejected | GraphUnknown:
    """The outbox's reading of a failed response."""
    try:
        body = response.json()
    except ValueError:
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        # No platform error to read: the request may have been processed.
        return GraphUnknown(f"http_{response.status_code}")
    code, number = _code(error), _number(error.get("code"))
    if number in RETRY_LATER:
        later = _regain(response.headers) if number in RATE_LIMITS else None
        return GraphNotSent(code, retry_after=later)
    return GraphRejected(code)


@dataclass
class HttpGraph:
    """``GraphApi`` over HTTP. ``client`` carries the transport.

    ``timeout`` bounds a whole request, connect to last byte: the client's own
    timeouts are per phase (a response that trickles in resets the read timer),
    and the outbox needs every send to end inside its lease.
    """

    client: httpx2.AsyncClient
    version: str  # the Graph API version, e.g. "v27.0" (``graph_api_version``)
    timeout: float  # seconds, ``graph_timeout_seconds``

    async def send_text(
        self,
        page_id: str,
        token: SecretStr,
        recipient_id: str,
        text: str,
        metadata: str,
    ) -> str:
        body = {
            "recipient": {"id": recipient_id},
            "messaging_type": "RESPONSE",
            "message": {"text": text, "metadata": metadata},
        }
        answer = await self._post(page_id, token, body)
        message_id = answer.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise GraphUnknown("no_message_id")
        return message_id

    async def send_action(
        self, page_id: str, token: SecretStr, recipient_id: str, action: str
    ) -> None:
        if action not in SENDER_ACTIONS:
            raise ValueError(f"unknown sender action {action!r}")
        await self._post(
            page_id, token, {"recipient": {"id": recipient_id}, "sender_action": action}
        )

    async def _post(
        self, page_id: str, token: SecretStr, body: dict[str, Any]
    ) -> dict[str, Any]:
        url = f"{GRAPH_HOST}/{self.version}/{page_id}/messages"
        headers = {"Authorization": f"Bearer {token.get_secret_value()}"}
        try:
            async with asyncio.timeout(self.timeout):
                response = await self.client.post(url, json=body, headers=headers)
        except TimeoutError as exc:  # the total ran out: it may have left
            raise GraphUnknown("timeout") from exc
        except (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout) as exc:
            raise GraphNotSent("connect") from exc  # it never left
        except httpx2.TimeoutException as exc:
            raise GraphUnknown("timeout") from exc  # it may have left
        except httpx2.TransportError as exc:
            raise GraphUnknown("transport") from exc
        if response.status_code != httpx2.codes.OK:
            failure = classify(response)
            log.warning("graph_error", reason=failure.code, status=response.status_code)
            raise failure
        try:
            answer = response.json()
        except ValueError as exc:
            raise GraphUnknown("bad_json") from exc
        if not isinstance(answer, dict):
            raise GraphUnknown("bad_json")
        return answer
