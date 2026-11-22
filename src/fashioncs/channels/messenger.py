"""Messenger webhook payloads: the signature check and the parser (Phase 6).

Every platform fact here is recorded with its source in ``docs/library-notes.md``
("Meta Messenger Platform", read 2026-11-22).

``verify_signature`` checks ``X-Hub-Signature-256`` (``sha256=<hex>``, an
HMAC-SHA256 under the app secret) in constant time, before anything is parsed.
Meta signs "an escaped unicode version of the payload, with lowercase hex
digits": the raw body is checked first, then the body with every non-ASCII
character written as a ``\\uXXXX`` escape, so a body sent with raw UTF-8 still
verifies. Both are the same bytes when the body is already ASCII.

``parse`` turns a page webhook into ``Incoming`` rows:

- a customer message (text, and whether it carried an image; nothing is
  fetched), with the event's ``timestamp``: deliveries that failed are retried
  and can arrive out of order, so a burst is ordered by it;
- an echo of a message the page sent (``is_echo``; sender is the page,
  recipient the customer). It never reaches the runner. Its ``app_id`` names
  the app that sent it (the Page Inbox has its own), and ``metadata`` is set
  only when the sender passed one: our replies carry their outbound id there.
  A ``metadata`` that is not one of ours (too long to be) is dropped, never a
  reason to refuse the delivery.

Unknown fields are ignored, and an event this parser does not handle (a
postback, a read receipt) is skipped.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SIGNATURE_PREFIX = "sha256="
SIGNATURE_HEX = re.compile(r"[0-9a-f]{64}")  # a SHA-256 digest, lowercased
CHANNEL = "messenger"
MAX_ID_CHARS = 128
MAX_APP_ID_CHARS = 32  # ``inbound_messages.echo_app_id``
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
    metadata: str | None = None  # ours fit MAX_ID_CHARS; others are dropped
    # Read leniently below: an odd value is dropped, never a refused delivery.
    app_id: Any = None


class _Event(_Model):
    sender: _Party
    recipient: _Party
    timestamp: Any = None  # epoch milliseconds; read leniently, like ``app_id``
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
    echo_app_id: str | None = None  # the app that sent an echo
    sent_at: datetime | None = None  # the event's platform timestamp


# ``_escaped`` runs before the signature is trusted, so it must cost the same
# per byte whatever the body holds: no Python step per character. ``json.dumps``
# writes every non-ASCII character as a lowercase ``\uXXXX`` (astral ones as a
# surrogate pair), in C; the escapes it also writes for ASCII characters are
# then undone with ``str.replace``, in C too. Its output is pure ASCII, so a
# private-use character can stand for an original backslash meanwhile.
_BACKSLASH = chr(0xE000)
_ASCII_ESCAPES = {
    '\\"': '"',
    "\\n": "\n",
    "\\r": "\r",
    "\\t": "\t",
    "\\b": "\b",
    "\\f": "\f",
}
_CONTROL_ESCAPES = {f"\\u{point:04x}": chr(point) for point in [*range(0x20), 0x7F]}


def _escaped(body: bytes) -> bytes | None:
    """The body as Meta signs it: non-ASCII as lowercase ``\\uXXXX`` escapes.

    Every ASCII character, a backslash included, stays as it is.
    """
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if text.isascii():
        return None  # already the signed form
    # Every backslash in json's output starts one escape, so a left-to-right
    # replace of "\\\\" finds exactly the original backslashes.
    out = json.dumps(text)[1:-1].replace("\\\\", _BACKSLASH)
    for escape, char in _ASCII_ESCAPES.items():
        out = out.replace(escape, char)
    if "\\u00" in out:  # a control character, or a non-ASCII one below U+0100
        for escape, char in _CONTROL_ESCAPES.items():
            out = out.replace(escape, char)
    return out.replace(_BACKSLASH, "\\").encode("ascii")


def _signs(secret: bytes, body: bytes, supplied: bytes) -> bool:
    expected = hmac.new(secret, body, hashlib.sha256).hexdigest().encode()
    return hmac.compare_digest(expected, supplied)


def verify_signature(secret: bytes, body: bytes, header: str | None) -> bool:
    """Whether ``header`` signs ``body`` under ``secret`` (constant time)."""
    if not secret or header is None or not header.startswith(SIGNATURE_PREFIX):
        return False
    # A header decoded as latin-1 may hold any character: only a well-formed
    # digest goes on (compare_digest would raise on a non-ASCII str), and a
    # malformed one costs no hashing or escaping of the body.
    hexdigest = header[len(SIGNATURE_PREFIX) :].lower()
    if SIGNATURE_HEX.fullmatch(hexdigest) is None:
        return False  # not a digest at all: no work on the body
    supplied = hexdigest.encode("ascii")
    if _signs(secret, body, supplied):
        return True
    escaped = _escaped(body)
    return escaped is not None and _signs(secret, escaped, supplied)


def _app_id(value: Any) -> str | None:
    """The app id as digits, if it is one that fits the column."""
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    text = str(value)
    ok = 0 < len(text) <= MAX_APP_ID_CHARS and text.isascii() and text.isdigit()
    return text if ok else None


def _sent_at(timestamp: Any) -> datetime | None:
    if isinstance(timestamp, bool) or not isinstance(timestamp, int | float):
        return None
    if not math.isfinite(timestamp) or timestamp <= 0:
        return None
    try:
        return datetime.fromtimestamp(timestamp / 1000, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _cut(text: str | None) -> str | None:
    return text[:MAX_TEXT_CHARS] if text is not None else None


def _ours(metadata: str | None) -> str | None:
    """The metadata if it could be one of our outbound ids."""
    if metadata is None or not 0 < len(metadata) <= MAX_ID_CHARS:
        return None
    return metadata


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
                    echo_metadata=_ours(message.metadata) if echo else None,
                    echo_app_id=_app_id(message.app_id) if echo else None,
                    sent_at=_sent_at(event.timestamp),
                )
            )
    return found
