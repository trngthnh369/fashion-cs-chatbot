"""Messenger webhook payloads: the signature check and the parser (Phase 6).

``verify_signature`` checks ``X-Hub-Signature-256`` (``sha256=<hex>``, an
HMAC-SHA256 of the raw body under the app secret) in constant time, before
anything is parsed. ``parse`` turns a page webhook into ``Incoming`` rows:

- a customer message (text, and whether it carried an image; nothing is
  fetched);
- an echo of a message the page sent (``is_echo``); it never reaches the
  runner, and our own replies carry their outbound id in ``metadata``.

Field names follow Meta's webhook reference as read before this slice; the
echo ``metadata`` and ``app_id`` fields and the delivery retries are not yet
verified against the live docs (phase-06 verification task). Unknown fields are
ignored, and an event this parser does not handle (a postback, a read
receipt) is skipped.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SIGNATURE_PREFIX = "sha256="
CHANNEL = "messenger"
MAX_ID_CHARS = 128
MAX_TEXT_CHARS = 20_000  # the runner cuts at its own scan limit and keeps the length


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _Party(_Model):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class _Attachment(_Model):
    type: str = Field(max_length=32)


class _Message(_Model):
    mid: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    text: str | None = None  # cut to MAX_TEXT_CHARS below, never refused
    attachments: tuple[_Attachment, ...] = ()
    is_echo: bool = False
    metadata: str | None = Field(default=None, max_length=MAX_ID_CHARS)


class _Event(_Model):
    sender: _Party
    recipient: _Party
    message: _Message | None = None


class _Entry(_Model):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    messaging: tuple[_Event, ...] = ()


class _Payload(_Model):
    object: str
    entry: tuple[_Entry, ...] = ()


@dataclass(frozen=True, slots=True)
class Incoming:
    """One stored row's worth of a webhook event."""

    kind: Literal["message", "echo"]
    message_id: str
    page_id: str
    user_id: str  # the customer: the sender of a message, the recipient of an echo
    text: str | None
    image_present: bool
    echo_metadata: str | None


def verify_signature(secret: bytes, body: bytes, header: str | None) -> bool:
    """Whether ``header`` signs ``body`` under ``secret`` (constant time)."""
    if not secret or header is None or not header.startswith(SIGNATURE_PREFIX):
        return False
    expected = hmac.new(secret, body, hashlib.sha256).hexdigest().encode()
    # Bytes, not str: a header decoded as latin-1 may hold any character, and
    # compare_digest refuses non-ASCII str (an error, where a refusal is meant).
    supplied = header[len(SIGNATURE_PREFIX) :].lower().encode("latin-1", "replace")
    return hmac.compare_digest(expected, supplied)


def _cut(text: str | None) -> str | None:
    return text[:MAX_TEXT_CHARS] if text is not None else None


class Unusable(ValueError):
    """A signed body this parser cannot read: answered 200, nothing stored."""


def parse(body: bytes) -> list[Incoming]:
    """The messages and echoes in a page webhook; anything else is skipped."""
    try:
        payload = _Payload.model_validate(json.loads(body))
    except (ValueError, ValidationError) as exc:  # JSON or shape
        raise Unusable(type(exc).__name__) from exc
    if payload.object != "page":
        raise Unusable("object")
    found: list[Incoming] = []
    for entry in payload.entry:
        for event in entry.messaging:
            message = event.message
            if message is None:
                continue  # postbacks, deliveries, reads: not handled here
            echo = message.is_echo
            user = event.recipient.id if echo else event.sender.id
            images = any(a.type == "image" for a in message.attachments)
            found.append(
                Incoming(
                    kind="echo" if echo else "message",
                    message_id=message.mid,
                    page_id=entry.id,
                    user_id=user,
                    text=None if echo else _cut(message.text),
                    image_present=images,
                    echo_metadata=message.metadata if echo else None,
                )
            )
    return found
