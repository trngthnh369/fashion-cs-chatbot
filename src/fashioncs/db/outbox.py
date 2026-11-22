"""The reply outbox: one row per reply, written with the reply turn (Phase 6).

``insert_outbound`` runs inside the runner's save transaction. The sender then
moves a row through ``pending`` -> ``sending`` -> ``sent`` / ``unknown`` /
``failed``, or ``suppressed`` when a send-time check fails. A row whose result
is unknown (the request may have left) is never sent again; the platform's echo
of our outbound id reconciles it. The text is nulled once the row is terminal.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import OutboundMessage

PENDING = "pending"
SENDING = "sending"
SENT = "sent"
UNKNOWN = "unknown"
FAILED = "failed"
SUPPRESSED = "suppressed"
TERMINAL = frozenset({SENT, UNKNOWN, FAILED, SUPPRESSED})
# The reason of a row whose lease ran out mid-send: the one ``unknown`` a late
# definite result may still settle (the sender that held it, same attempt).
SENDER_LOST = "sender_lost"


class Recipient(Protocol):
    @property
    def conversation_id(self) -> str: ...
    @property
    def channel(self) -> str: ...
    @property
    def page_id(self) -> str: ...
    @property
    def user_id(self) -> str: ...


def outbound_id(conversation_id: str, seq: int) -> str:
    """The reply turn's id: also the metadata the platform echoes back."""
    return f"{conversation_id}-{seq}"


async def insert_outbound(
    session: AsyncSession,
    to: Recipient,
    seq: int,
    text: str,
    exempt_takeover: bool,
    now: datetime,
) -> None:
    session.add(
        OutboundMessage(
            outbound_id=outbound_id(to.conversation_id, seq),
            conversation_id=to.conversation_id,
            seq=seq,
            channel=to.channel,
            page_id=to.page_id,
            user_id=to.user_id,
            text=text,
            exempt_takeover=exempt_takeover,
            status=PENDING,
            attempts=0,
            not_before=now,
            created_at=now,
        )
    )


async def finish(
    session: AsyncSession,
    row: OutboundMessage,
    status: str,
    now: datetime,
    reason: str | None = None,
    platform_message_id: str | None = None,
) -> None:
    """A terminal state: the text goes, the ids and the outcome stay."""
    row.status = status
    row.reason = reason
    row.text = None
    row.lease_until = None
    if platform_message_id is not None:
        row.platform_message_id = platform_message_id
    if status == SENT:
        row.sent_at = now
    if status == UNKNOWN:
        row.unknown_at = now  # the unconfirmed-reply sweep counts from here


async def reconcile_echo(
    session: AsyncSession,
    echoed_outbound_id: str,
    page_id: str,
    user_id: str,
    message_id: str,
    now: datetime,
) -> bool:
    """Our own reply came back as an echo: a send whose result was unknown is sent.

    The echo must name the row's page and customer too: ``metadata`` is a
    field any app on the page can set, so the id alone is not enough.
    """
    result = await session.execute(
        update(OutboundMessage)
        .where(
            OutboundMessage.outbound_id == echoed_outbound_id,
            OutboundMessage.page_id == page_id,
            OutboundMessage.user_id == user_id,
            OutboundMessage.status.in_((UNKNOWN, SENDING)),
        )
        .values(
            status=SENT,
            platform_message_id=message_id,
            sent_at=now,
            text=None,
            lease_until=None,
            reason="echo",
        )
        .returning(OutboundMessage.outbound_id)
    )
    return result.scalar_one_or_none() is not None


async def in_outbox(
    session: AsyncSession,
    echoed_outbound_id: str | None,
    message_id: str,
    page_id: str,
    user_id: str,
) -> bool:
    """Whether an echo is of a reply we wrote, whatever that row's status.

    By the platform's message id, which the sender stores once the send
    answers, and by our outbound id (the echo's ``metadata``) when the caller
    passes one; for this page and customer only. ``metadata`` is a field any
    app on the page can set, so a caller that can tell our app by its id
    passes None: a forged id must not hide a staff reply.
    """
    match = OutboundMessage.platform_message_id == message_id
    if echoed_outbound_id is not None:
        match = or_(match, OutboundMessage.outbound_id == echoed_outbound_id)
    found = await session.scalar(
        select(OutboundMessage.outbound_id)
        .where(
            OutboundMessage.page_id == page_id,
            OutboundMessage.user_id == user_id,
            match,
        )
        .limit(1)
    )
    return found is not None


async def unconfirmed(
    session: AsyncSession, before: datetime, limit: int
) -> list[OutboundMessage]:
    """``unknown`` rows no echo confirmed since ``before``, not yet reported.

    Locked, skipping rows another sweep holds, so two sweeps count each once.
    A row that became unknown without ``unknown_at`` (code from before
    migration 0019, during a rolling deploy) counts from its ``created_at``.
    """
    became = func.coalesce(OutboundMessage.unknown_at, OutboundMessage.created_at)
    rows = await session.scalars(
        select(OutboundMessage)
        .where(
            OutboundMessage.status == UNKNOWN,
            OutboundMessage.unconfirmed_alerted_at.is_(None),
            became <= before,
        )
        .order_by(became)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    return list(rows)


async def reported_unconfirmed(
    session: AsyncSession, page_id: str | None, limit: int
) -> list[OutboundMessage]:
    """Replies staff were told about that are still unconfirmed, newest first."""
    query = select(OutboundMessage).where(
        OutboundMessage.status == UNKNOWN,
        OutboundMessage.unconfirmed_alerted_at.is_not(None),
    )
    if page_id is not None:
        query = query.where(OutboundMessage.page_id == page_id)
    rows = await session.scalars(
        query.order_by(OutboundMessage.unconfirmed_alerted_at.desc()).limit(limit)
    )
    return list(rows)


async def expire_sending(session: AsyncSession, now: datetime) -> int:
    """A send whose sender died mid-request: its result is unknown, never resent."""
    rows = await session.scalars(
        select(OutboundMessage)
        .where(OutboundMessage.status == SENDING, OutboundMessage.lease_until < now)
        .with_for_update(skip_locked=True)
    )
    count = 0
    for row in rows:
        await finish(session, row, UNKNOWN, now, reason=SENDER_LOST)
        count += 1
    return count
