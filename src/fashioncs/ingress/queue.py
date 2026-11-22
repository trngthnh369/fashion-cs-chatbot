"""The durable inbound queue: a Postgres table, claimed under a lease (Phase 6).

The webhook's committed insert is the enqueue: a row exists before the platform
hears 200, and a redelivery (same message id) stores nothing. A worker claims
the oldest eligible row and owns it until its lease ends; a worker that died
leaves a row whose lease ran out, and the next claim takes it again (the crash
sweeper). Completing or deferring a row needs the claim token, so a worker
whose lease was taken over cannot overwrite the new owner's result.

Order within a conversation: a pending or processing row blocks the later rows
of its conversation; a deferred row (a replay waiting for its time) does not,
so one held write never stalls the customer's next message. Claims run one at
a time under an advisory lock, so two workers never take two rows of one
conversation at once.

Counting: ``attempts`` is the claims since the row's last outcome. A crash (a
lease that ran out), an error or a state conflict adds one and keeps it; an
outcome that sends the row back for a replay starts it again. The worker
fails a row claimed more than ``ingress_max_attempts`` times without an outcome
(and alerts staff), so a message that kills its worker cannot loop.
``replays`` counts the shared-budget refusals alone (the replay cap).

The lease must outlast a turn: nothing renews it while the runner works. A
turn that outlives it can run twice; the state-version check keeps the second
reply out and the token keeps the second result out (logged ``claim_lost``).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from sqlalchemy import and_, exists, func, or_, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from fashioncs.channels.messenger import CHANNEL, Incoming
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.models import InboundMessage

Sessions = async_sessionmaker[AsyncSession]
Status = Literal["pending", "processing", "deferred", "done", "expired", "failed"]
# One key for every claim: claims are short, and serialising them keeps one
# conversation's rows from being taken by two workers at once.
CLAIM_LOCK = 0x6673_6971  # "fsiq"


@dataclass(frozen=True, slots=True)
class Claim:
    """A claimed row: everything the worker needs, and the token that fences it."""

    queue_id: int
    token: str
    message_id: str
    page_id: str
    user_id: str
    conversation_id: str
    kind: Literal["message", "echo"]
    text: str | None
    image_present: bool
    echo_metadata: str | None
    attempts: int  # claims since the last outcome, this one included
    replays: int  # shared-budget refusals so far
    received_at: datetime


async def enqueue(
    session: AsyncSession, messages: list[Incoming], now: datetime
) -> int:
    """Store each message once (by platform message id); the count stored."""
    stored = 0
    for m in messages:
        result = await session.execute(
            insert(InboundMessage)
            .values(
                message_id=m.message_id,
                channel=CHANNEL,
                page_id=m.page_id,
                user_id=m.user_id,
                conversation_id=conversation_id_for(CHANNEL, m.page_id, m.user_id),
                kind=m.kind,
                text=m.text,
                image_present=m.image_present,
                echo_metadata=m.echo_metadata,
                status="pending",
                attempts=0,
                not_before=now,
                received_at=now,
            )
            .on_conflict_do_nothing(index_elements=["message_id"])
            .returning(InboundMessage.queue_id)
        )
        stored += result.scalar_one_or_none() is not None
    return stored


def _claimable(now: datetime) -> object:
    m = InboundMessage
    earlier = aliased(InboundMessage)
    waiting = and_(m.status.in_(("pending", "deferred")), m.not_before <= now)
    abandoned = and_(m.status == "processing", m.lease_until <= now)
    # An earlier row of the same conversation still to run blocks this one.
    blocked = exists().where(
        earlier.conversation_id == m.conversation_id,
        earlier.queue_id < m.queue_id,
        or_(
            earlier.status == "pending",
            and_(earlier.status == "processing", earlier.lease_until > now),
        ),
    )
    # A row of the same conversation running right now blocks every other one.
    running = exists().where(
        earlier.conversation_id == m.conversation_id,
        earlier.queue_id != m.queue_id,
        earlier.status == "processing",
        earlier.lease_until > now,
    )
    deferred_ok = m.status == "deferred"
    return and_(
        or_(waiting, abandoned),
        or_(deferred_ok, ~blocked),
        ~running,
    )


async def _next(session: AsyncSession, now: datetime) -> InboundMessage | None:
    return await session.scalar(
        select(InboundMessage)
        .where(_claimable(now))  # type: ignore[arg-type]
        .order_by(InboundMessage.queue_id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )


def _close(row: InboundMessage, status: str, now: datetime, reason: str | None) -> None:
    row.status = status
    row.reason = reason
    row.text = None
    row.lease_until = None
    row.claim_token = None
    row.done_at = now


async def claim(sessions: Sessions, now: datetime, lease: timedelta) -> Claim | None:
    """Take the oldest eligible row for ``lease``; None when nothing is due."""
    async with sessions.begin() as session:
        await session.execute(
            text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK}
        )
        row = await _next(session, now)
        if row is None:
            return None
        token = secrets.token_hex(8)
        row.status = "processing"
        row.lease_until = now + lease
        row.claim_token = token
        row.attempts = row.attempts + 1
        return Claim(
            queue_id=row.queue_id,
            token=token,
            message_id=row.message_id,
            page_id=row.page_id,
            user_id=row.user_id,
            conversation_id=row.conversation_id,
            kind="echo" if row.kind == "echo" else "message",
            text=row.text,
            image_present=row.image_present,
            echo_metadata=row.echo_metadata,
            attempts=row.attempts,
            replays=row.replays,
            received_at=row.received_at,
        )


async def _owned(session: AsyncSession, c: Claim) -> InboundMessage | None:
    return await session.scalar(
        select(InboundMessage)
        .where(
            InboundMessage.queue_id == c.queue_id,
            InboundMessage.claim_token == c.token,
            InboundMessage.status == "processing",
        )
        .with_for_update()
    )


async def finish(
    sessions: Sessions,
    c: Claim,
    status: Literal["done", "expired", "failed"],
    now: datetime,
    reason: str | None = None,
) -> bool:
    """Close the row; its text goes (the turn holds it). False: not ours any more."""
    async with sessions.begin() as session:
        row = await _owned(session, c)
        if row is None:
            return False
        _close(row, status, now, reason)
        return True


async def defer(
    sessions: Sessions,
    c: Claim,
    at: datetime,
    reason: str,
    blocking: bool = False,
    refused: bool = False,
) -> bool:
    """Run the row again at ``at``. ``blocking``: later rows of its chat wait.

    A replay (a held write, a spent budget: ``refused``) is ``deferred``, lets
    the chat go on and starts the attempt count again; a row that failed for a
    passing reason goes back to ``pending`` and keeps its count.
    """
    async with sessions.begin() as session:
        row = await _owned(session, c)
        if row is None:
            return False
        if not blocking:
            row.attempts = 0
        if refused:
            row.replays = row.replays + 1
        row.status = "pending" if blocking else "deferred"
        row.reason = reason
        row.not_before = at
        row.lease_until = None
        row.claim_token = None
        return True


async def depth(sessions: Sessions) -> int:
    """Rows still to run (for an operator's status line)."""
    async with sessions() as session:
        value = await session.scalar(
            select(func.count())
            .select_from(InboundMessage)
            .where(InboundMessage.status.in_(("pending", "processing", "deferred")))
        )
        return int(value or 0)
