"""The durable inbound queue: a Postgres table, claimed under a lease (Phase 6).

The webhook's committed insert is the enqueue: a row exists before the platform
hears 200, and a redelivery (same message id) stores nothing. A worker claims
the oldest eligible row of a chat, together with the rest of its burst, and
owns them until the lease ends; the worker renews the lease while the turn
runs. A worker that died leaves rows whose lease ran out, and the next claim
takes them again (the crash sweeper). Every change to a claimed row needs the
claim token, so a worker whose hold was taken over cannot overwrite the new
holder's result; the runner checks the same token inside every state save.

Debounce (``ingress.debounce``): a message row's ``not_before`` is its hold. A
chat's burst is claimable once every fresh message in it is past its hold, and
the claim takes all of them (at most ``MAX_BURST``): one turn answers them.

Order within a conversation: a pending or processing row blocks the later rows
of its conversation; a deferred row (a replay waiting for its time) does not,
so one held write never stalls the customer's next message. Claims run one at
a time under an advisory lock, so two workers never take two rows of one
conversation at once.

Counting: ``attempts`` is the claims since the row's last outcome. A crash (a
lease that ran out), an error or a state conflict adds one and keeps it; an
outcome that sends the row back for a replay starts it again. The worker
fails a burst claimed more than ``ingress_max_attempts`` times without an
outcome (and alerts staff), so a message that kills its worker cannot loop.
``replays`` counts the shared-budget refusals alone (the replay cap).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from sqlalchemy import and_, exists, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from fashioncs.channels.messenger import CHANNEL, Incoming
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.models import InboundMessage
from fashioncs.ingress.debounce import Debounce, is_greeting

Sessions = async_sessionmaker[AsyncSession]
Status = Literal["pending", "processing", "deferred", "done", "expired", "failed"]
# One key for every claim: claims are short, and serialising them keeps one
# conversation's rows from being taken by two workers at once.
CLAIM_LOCK = 0x6673_6971  # "fsiq"
# Messages one turn answers at most; later ones wait for the next turn.
MAX_BURST = 20
MERGED = "burst"  # the reason of a row answered by its burst's turn


@dataclass(frozen=True, slots=True)
class Part:
    """An earlier message of the claimed burst."""

    queue_id: int
    message_id: str
    text: str | None
    image_present: bool
    platform_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class Claim:
    """A claimed burst: its newest row's fields, the earlier ones, the token."""

    queue_id: int  # the newest row: the turn's message
    token: str
    message_id: str
    page_id: str
    user_id: str
    conversation_id: str
    kind: Literal["message", "echo"]
    text: str | None
    image_present: bool
    echo_metadata: str | None
    attempts: int  # claims since the last outcome, this one included (the most)
    replays: int  # shared-budget refusals so far
    received_at: datetime
    parts: tuple[Part, ...] = ()
    platform_at: datetime | None = None
    echo_app_id: str | None = None

    @property
    def batch(self) -> tuple[int, ...]:
        return (*(p.queue_id for p in self.parts), self.queue_id)


async def _open_burst(session: AsyncSession, conversation_id: str) -> list[Any]:
    """The chat's fresh messages still waiting for their turn, oldest first."""
    rows = await session.execute(
        select(InboundMessage.received_at, InboundMessage.text)
        .where(
            InboundMessage.conversation_id == conversation_id,
            InboundMessage.kind == "message",
            InboundMessage.status == "pending",
            InboundMessage.attempts == 0,  # never a row in a retry's backoff
        )
        .order_by(InboundMessage.queue_id)
        .limit(MAX_BURST)  # a flood costs one bounded read per message
    )
    return list(rows)


async def _hold(
    session: AsyncSession,
    m: Incoming,
    conversation_id: str,
    now: datetime,
    debounce: Debounce | None,
) -> datetime:
    """The message's ``not_before``; a real question also ends a greeting's wait."""
    if debounce is None or m.kind != "message":
        return now
    known = await session.scalar(
        select(InboundMessage.queue_id).where(InboundMessage.message_id == m.message_id)
    )
    if known is not None:  # a redelivery stores nothing and moves nothing
        return now
    burst = await _open_burst(session, conversation_id)
    first = burst[0].received_at if burst else None
    greeting = is_greeting(m.text) and all(is_greeting(r.text) for r in burst)
    until = debounce.hold(now, first, greeting)
    if not greeting and burst:
        # The burst is no longer only greetings: nothing in it waits longer.
        await session.execute(
            update(InboundMessage)
            .where(
                InboundMessage.conversation_id == conversation_id,
                InboundMessage.kind == "message",
                InboundMessage.status == "pending",
                InboundMessage.attempts == 0,
                InboundMessage.not_before > until,
            )
            .values(not_before=until)
        )
    return until


async def enqueue(
    session: AsyncSession,
    messages: list[Incoming],
    now: datetime,
    debounce: Debounce | None = None,
) -> int:
    """Store each message once (by platform message id); the count stored."""
    stored = 0
    for m in messages:
        conv = conversation_id_for(CHANNEL, m.page_id, m.user_id)
        result = await session.execute(
            insert(InboundMessage)
            .values(
                message_id=m.message_id,
                channel=CHANNEL,
                page_id=m.page_id,
                user_id=m.user_id,
                conversation_id=conv,
                kind=m.kind,
                text=m.text,
                image_present=m.image_present,
                echo_metadata=m.echo_metadata,
                echo_app_id=m.echo_app_id,
                platform_at=m.sent_at,
                status="pending",
                attempts=0,
                not_before=await _hold(session, m, conv, now, debounce),
                received_at=now,
            )
            .on_conflict_do_nothing(index_elements=["message_id"])
            .returning(InboundMessage.queue_id)
        )
        stored += result.scalar_one_or_none() is not None
    return stored


def _claimable(now: datetime) -> object:
    m = InboundMessage
    other = aliased(InboundMessage)
    waiting = and_(m.status.in_(("pending", "deferred")), m.not_before <= now)
    abandoned = and_(m.status == "processing", m.lease_until <= now)
    # An earlier row of the same conversation still to run blocks this one.
    blocked = exists().where(
        other.conversation_id == m.conversation_id,
        other.queue_id < m.queue_id,
        or_(
            other.status == "pending",
            and_(other.status == "processing", other.lease_until > now),
        ),
    )
    # A row of the same conversation running right now blocks every other one.
    running = exists().where(
        other.conversation_id == m.conversation_id,
        other.queue_id != m.queue_id,
        other.status == "processing",
        other.lease_until > now,
    )
    # A later message of its burst still in its hold: the burst is not settled.
    unsettled = exists().where(
        other.conversation_id == m.conversation_id,
        other.queue_id > m.queue_id,
        other.kind == "message",
        other.status == "pending",
        other.not_before > now,
    )
    deferred_ok = m.status == "deferred"
    settled = or_(m.status != "pending", m.kind != "message", ~unsettled)
    return and_(or_(waiting, abandoned), or_(deferred_ok, ~blocked), ~running, settled)


async def _next(session: AsyncSession, now: datetime) -> InboundMessage | None:
    return await session.scalar(
        select(InboundMessage)
        .where(_claimable(now))  # type: ignore[arg-type]
        .order_by(InboundMessage.queue_id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )


async def _later(
    session: AsyncSession, first: InboundMessage, after: int, now: datetime, room: int
) -> list[InboundMessage]:
    """The burst's later messages: fresh and due, or left by a dead worker."""
    if room <= 0:
        return []
    m = InboundMessage
    rows = await session.scalars(
        select(m)
        .where(
            m.conversation_id == first.conversation_id,
            m.kind == "message",
            m.queue_id > after,
            or_(
                and_(m.status == "pending", m.not_before <= now),
                and_(m.status == "processing", m.lease_until <= now),
            ),
        )
        .order_by(m.queue_id)
        .limit(room)
        .with_for_update(skip_locked=True)
    )
    return list(rows)


def _take(rows: list[InboundMessage], token: str, until: datetime) -> None:
    for row in rows:
        row.status = "processing"
        row.lease_until = until
        row.claim_token = token
        row.attempts = row.attempts + 1


def _claim_of(rows: list[InboundMessage], token: str, attempts: int) -> Claim:
    *earlier, row = rows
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
        attempts=max(attempts, *(r.attempts for r in rows)),
        replays=row.replays,
        received_at=row.received_at,
        parts=tuple(
            Part(r.queue_id, r.message_id, r.text, r.image_present, r.platform_at)
            for r in earlier
        ),
        platform_at=row.platform_at,
        echo_app_id=row.echo_app_id,
    )


async def _lock(session: AsyncSession) -> None:
    await session.execute(
        text("SELECT pg_advisory_xact_lock(:key)"), {"key": CLAIM_LOCK}
    )


async def claim(sessions: Sessions, now: datetime, lease: timedelta) -> Claim | None:
    """Take the oldest eligible row and the rest of its burst for ``lease``.

    An echo and a replay (``deferred``) are taken alone: a replay's burst is
    already stored, and the runner reads it from the stored turns.
    """
    async with sessions.begin() as session:
        await _lock(session)
        row = await _next(session, now)
        if row is None:
            return None
        rows = [row]
        if row.kind == "message" and row.status != "deferred":
            rows += await _later(session, row, row.queue_id, now, MAX_BURST - 1)
        token = secrets.token_hex(8)
        _take(rows, token, now + lease)
        return _claim_of(rows, token, 0)


async def extend(
    sessions: Sessions, c: Claim, now: datetime, lease: timedelta
) -> Claim | None:
    """Add the chat's newer messages to the held burst (a supersede).

    None: nothing newer, or the hold is gone. Newer messages still in their
    hold are taken too: the turn starts again now, with all of them.
    """
    async with sessions.begin() as session:
        await _lock(session)
        held = list(
            await session.scalars(
                select(InboundMessage)
                .where(
                    InboundMessage.claim_token == c.token,
                    InboundMessage.status == "processing",
                )
                .order_by(InboundMessage.queue_id)
                .with_for_update()
            )
        )
        if len(held) != len(c.batch):
            return None
        room = MAX_BURST - len(held)
        m = InboundMessage
        newer = list(
            await session.scalars(
                select(m)
                .where(
                    m.conversation_id == c.conversation_id,
                    m.kind == "message",
                    m.status == "pending",
                    m.queue_id > c.queue_id,
                )
                .order_by(m.queue_id)
                .limit(max(room, 0))
                .with_for_update(skip_locked=True)
            )
        )
        if not newer:
            return None
        _take(newer, c.token, now + lease)
        for row in held:
            row.lease_until = now + lease
        return _claim_of([*held, *newer], c.token, c.attempts)


async def renew(sessions: Sessions, c: Claim, until: datetime) -> bool:
    """Push the held burst's lease to ``until``; False: the hold is gone."""
    async with sessions.begin() as session:
        result = await session.execute(
            update(InboundMessage)
            .where(
                InboundMessage.claim_token == c.token,
                InboundMessage.status == "processing",
            )
            .values(lease_until=until)
            .returning(InboundMessage.queue_id)
        )
        return len(result.all()) == len(c.batch)


async def holds(session: AsyncSession, c: Claim) -> bool:
    """The burst is still this claim's (its newest row locked until commit)."""
    found = await session.scalar(
        select(InboundMessage.queue_id)
        .where(
            InboundMessage.queue_id == c.queue_id,
            InboundMessage.claim_token == c.token,
            InboundMessage.status == "processing",
        )
        .with_for_update(read=True)
    )
    return found is not None


async def newer_waiting(session: AsyncSession, c: Claim) -> bool:
    """A newer message of the chat arrived after this burst was taken, and the
    burst still has room for it (a full burst answers what it holds)."""
    if len(c.batch) >= MAX_BURST:
        return False
    m = InboundMessage
    found = await session.scalar(
        select(m.queue_id)
        .where(
            m.conversation_id == c.conversation_id,
            m.kind == "message",
            m.status == "pending",
            m.queue_id > c.queue_id,
        )
        .limit(1)
    )
    return found is not None


async def _held(session: AsyncSession, c: Claim) -> list[InboundMessage] | None:
    rows = list(
        await session.scalars(
            select(InboundMessage)
            .where(
                InboundMessage.claim_token == c.token,
                InboundMessage.status == "processing",
            )
            .order_by(InboundMessage.queue_id)
            .with_for_update()
        )
    )
    return rows if rows and rows[-1].queue_id == c.queue_id else None


def _close(row: InboundMessage, status: str, now: datetime, reason: str | None) -> None:
    row.status = status
    row.reason = reason
    row.text = None
    row.lease_until = None
    row.claim_token = None
    row.done_at = now


async def finish(
    sessions: Sessions,
    c: Claim,
    status: Literal["done", "expired", "failed"],
    now: datetime,
    reason: str | None = None,
) -> bool:
    """Close the burst; the text goes (the turns hold it). False: not ours."""
    async with sessions.begin() as session:
        rows = await _held(session, c)
        if rows is None:
            return False
        *earlier, newest = rows
        for row in earlier:
            _close(row, status, now, MERGED if status == "done" else reason)
        _close(newest, status, now, reason)
        return True


async def defer(
    sessions: Sessions,
    c: Claim,
    at: datetime,
    reason: str,
    blocking: bool = False,
    refused: bool = False,
    now: datetime | None = None,
) -> bool:
    """Run the burst again at ``at``. ``blocking``: later rows of its chat wait.

    A replay (a held write, a spent budget: ``refused``) keeps only the newest
    row, ``deferred``: the earlier ones are stored turns the replay reads again,
    so they are done. It lets the chat go on and starts the attempt count again.
    A burst that failed for a passing reason goes back to ``pending`` whole and
    keeps its count.
    """
    async with sessions.begin() as session:
        rows = await _held(session, c)
        if rows is None:
            return False
        *earlier, newest = rows
        for row in rows if blocking else [newest]:
            row.status = "pending" if blocking else "deferred"
            row.reason = reason
            row.not_before = at
            row.lease_until = None
            row.claim_token = None
        if not blocking:
            for row in earlier:
                _close(row, "done", now or at, MERGED)
            newest.attempts = 0
            if refused:
                newest.replays = newest.replays + 1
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
