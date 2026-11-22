"""The Messenger webhook: the subscription handshake and event delivery.

``GET``: Meta's handshake. The challenge comes back as plain text only when the
verify token matches (constant time); anything else is 403.

``POST``, in this order:

1. read the raw body, refusing more than ``webhook_max_body_bytes`` while
   reading (413);
2. verify ``X-Hub-Signature-256`` over those exact bytes, before any parsing:
   no secret configured, or a bad signature, is 401 and stores nothing;
3. parse; a signed body this parser cannot read is 200 with nothing stored
   (a retry would bring the same body back);
4. drop events of pages outside the allow-list;
5. store the rest in ``inbound_messages`` (a redelivery stores nothing), each
   message held for the debounce, and commit; only then 200. A store failure
   is 500, so the platform retries.

Nothing is fetched (attachments only set ``image_present``), and nothing the
customer wrote is logged: counts and codes only.
"""

from __future__ import annotations

import hmac
from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Request, Response
from fastapi.responses import PlainTextResponse

from fashioncs.channels.messenger import Unusable, parse, verify_signature
from fashioncs.ingress.debounce import Debounce
from fashioncs.ingress.queue import enqueue

log = structlog.get_logger(__name__)

router = APIRouter()
PATH = "/webhooks/messenger"
SIGNATURE_HEADER = "X-Hub-Signature-256"
MAX_CHALLENGE_CHARS = 128
OK = "EVENT_RECEIVED"


class TooLarge(Exception):
    pass


async def _body(request: Request, limit: int) -> bytes:
    """The raw body, refused as soon as it passes ``limit`` bytes."""
    declared = request.headers.get("content-length")
    # isascii first: "²".isdigit() is true and int("²") raises.
    if (
        declared is not None
        and declared.isascii()
        and declared.isdigit()
        and int(declared) > limit
    ):
        raise TooLarge
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise TooLarge
        chunks.append(chunk)
    return b"".join(chunks)


@router.get(PATH)
async def handshake(request: Request) -> Response:
    settings = request.app.state.settings
    params = request.query_params
    token = settings.messenger_verify_token
    given = params.get("hub.verify_token", "")
    challenge = params.get("hub.challenge", "")
    ok = (
        token is not None
        and params.get("hub.mode") == "subscribe"
        and hmac.compare_digest(given.encode(), token.get_secret_value().encode())
        and 0 < len(challenge) <= MAX_CHALLENGE_CHARS
        and challenge.isascii()
        and challenge.isalnum()
    )
    if not ok:
        log.warning("webhook_handshake_refused")
        return PlainTextResponse("forbidden", status_code=403)
    return PlainTextResponse(challenge)


@router.post(PATH)
async def deliver(request: Request) -> Response:
    settings = request.app.state.settings
    try:
        body = await _body(request, settings.webhook_max_body_bytes)
    except TooLarge:
        log.warning("webhook_too_large")
        return PlainTextResponse("too large", status_code=413)
    secret = settings.messenger_app_secret
    signature = request.headers.get(SIGNATURE_HEADER)
    key = secret.get_secret_value().encode() if secret is not None else b""
    if not verify_signature(key, body, signature):
        log.warning("webhook_signature_refused", reason="unset" if not key else "bad")
        return PlainTextResponse("unauthorized", status_code=401)
    try:
        events = parse(body)
    except Unusable as exc:
        log.warning("webhook_unusable", reason=str(exc))
        return PlainTextResponse(OK)
    pages = settings.messenger_page_tokens
    allowed = [e for e in events if e.page_id in pages]
    if len(allowed) < len(events):
        log.warning("webhook_page_not_allowed", checked=len(events) - len(allowed))
    clock = request.app.state.clock
    now: datetime = clock() if clock is not None else datetime.now(UTC)
    async with request.app.state.sessions.begin() as session:
        stored = await enqueue(session, allowed, now, Debounce.from_settings(settings))
    log.info("webhook_stored", checked=len(allowed), new=stored)
    return PlainTextResponse(OK)
