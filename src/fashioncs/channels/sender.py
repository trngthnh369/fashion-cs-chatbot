"""The outbox sender: the send-time checks, then the platform (Phase 6).

Right before every attempt, in one transaction with the conversation row
locked (``FOR SHARE``, so a staff take waits for the check to commit), the
sender re-checks what may have changed since the reply was written:

- the kill switch (this page or global);
- the takeover, except the turn's own handoff acknowledgement while no staff
  member holds the chat (``exempt_takeover``, the runner's own rule);
- the 24-hour window (anchored at the newest customer message);
- the page allow-list (a page with no token is never sent to).

A failed check suppresses the row for good. A passed one marks it ``sending``
under a lease and commits before the request goes out; a sender that dies
mid-request leaves a ``sending`` row that turns ``unknown``, never re-sent.
A sender whose lease ran out while its request was still open may still settle
that row with a definite result (same attempt): sent, or refused; a request that
never left is then failed, not retried, since later replies may have gone.

Order: a row waits while an earlier reply of its conversation is ``pending``
or ``sending``, so a retry in backoff or a second sender cannot let a later
reply overtake it. The checks run between the commit and the request, so a
take or a kill switch landing during the request itself cannot stop it; the
real client bounds that with its timeout.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import structlog
from pydantic import SecretStr
from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from fashioncs.channels.graph import GraphApi, GraphNotSent, GraphRejected, GraphUnknown
from fashioncs.config import Settings
from fashioncs.db import outbox
from fashioncs.db.guards import bot_disabled, newest_customer_at
from fashioncs.db.models import Conversation, OutboundMessage
from fashioncs.guards.pre import window_open

log = structlog.get_logger(__name__)

Sessions = async_sessionmaker[AsyncSession]
Sent = Literal["sent", "suppressed", "retry", "failed", "unknown"]


@dataclass(frozen=True, slots=True)
class SendLimits:
    window: timedelta
    max_attempts: int
    retry: timedelta
    lease: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> SendLimits:
        return cls(
            window=timedelta(hours=settings.guard_window_hours),
            max_attempts=settings.outbox_max_attempts,
            retry=timedelta(seconds=settings.outbox_retry_seconds),
            lease=timedelta(seconds=settings.outbox_lease_seconds),
        )


@dataclass(frozen=True, slots=True)
class _Ready:
    outbound_id: str
    page_id: str
    user_id: str
    text: str
    attempts: int


async def _blocked(
    session: AsyncSession,
    row: OutboundMessage,
    tokens: Mapping[str, SecretStr],
    now: datetime,
    window: timedelta,
) -> str | None:
    """Why this row must not go out now; None: it may."""
    if row.page_id not in tokens:
        return "page_not_allowed"
    chat = await session.scalar(
        select(Conversation)
        .where(Conversation.conversation_id == row.conversation_id)
        .with_for_update(read=True)
    )
    if chat is None:
        return "no_conversation"
    if await bot_disabled(session, row.page_id):
        return "kill_switch"
    own_ack = row.exempt_takeover and chat.takeover_by is None
    if chat.takeover and not own_ack:
        return "takeover"
    newest = await newest_customer_at(session, row.conversation_id)
    if newest is None or not window_open(newest, now, window):
        return "window"
    return None


def _in_turn() -> object:
    """No earlier reply of the same conversation is still to go out."""
    row, earlier = OutboundMessage, aliased(OutboundMessage)
    return ~exists().where(
        earlier.conversation_id == row.conversation_id,
        earlier.seq < row.seq,
        earlier.status.in_((outbox.PENDING, outbox.SENDING)),
    )


@dataclass
class Sender:
    sessions: Sessions
    graph: GraphApi
    tokens: Mapping[str, SecretStr]
    limits: SendLimits
    clock: Callable[[], datetime]

    async def _take(self) -> _Ready | Sent | None:
        """Claim the oldest due row and check it; None when nothing is due."""
        now = self.clock()
        async with self.sessions.begin() as session:
            await outbox.expire_sending(session, now)
            row = await session.scalar(
                select(OutboundMessage)
                .where(
                    OutboundMessage.status == outbox.PENDING,
                    OutboundMessage.not_before <= now,
                    _in_turn(),  # type: ignore[arg-type]
                )
                .order_by(OutboundMessage.created_at, OutboundMessage.seq)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if row is None:
                return None
            why = await _blocked(session, row, self.tokens, now, self.limits.window)
            if why is not None or row.text is None:
                await outbox.finish(session, row, outbox.SUPPRESSED, now, why)
                log.info("reply_suppressed", reason=why or "no_text")
                return "suppressed"
            row.status = outbox.SENDING
            row.attempts = row.attempts + 1
            row.lease_until = now + self.limits.lease
            return _Ready(
                row.outbound_id, row.page_id, row.user_id, row.text, row.attempts
            )

    async def run_once(self) -> Sent | None:
        """Send one due reply; None when the outbox has nothing due."""
        ready = await self._take()
        if ready is None or isinstance(ready, str):
            return ready
        try:
            message_id = await self.graph.send_text(
                ready.page_id,
                self.tokens[ready.page_id],
                ready.user_id,
                ready.text,
                ready.outbound_id,
            )
        except GraphNotSent as exc:
            return await self._never_left(ready, exc.code)
        except GraphRejected as exc:
            return await self._close(ready, outbox.FAILED, exc.code)
        except GraphUnknown as exc:
            return await self._close(ready, outbox.UNKNOWN, exc.code)
        except Exception as exc:  # a timeout or anything else: it may have left
            log.warning("send_unknown", error=type(exc).__name__)
            return await self._close(ready, outbox.UNKNOWN, "unknown")
        return await self._close(ready, outbox.SENT, None, message_id)

    async def _row(
        self, session: AsyncSession, ready: _Ready
    ) -> tuple[OutboundMessage | None, bool]:
        """The row if this attempt may still settle it, and whether it lapsed."""
        row = await session.get(
            OutboundMessage, ready.outbound_id, with_for_update=True
        )
        if row is None:  # pragma: no cover - rows are never deleted
            raise LookupError(ready.outbound_id)
        if row.attempts != ready.attempts:
            return None, False
        if row.status == outbox.SENDING:
            return row, False
        lapsed = row.status == outbox.UNKNOWN and row.reason == outbox.SENDER_LOST
        # Anything else was settled already (an echo): leave it as it is.
        return (row, True) if lapsed else (None, False)

    async def _close(
        self,
        ready: _Ready,
        status: str,
        reason: str | None,
        message_id: str | None = None,
    ) -> Sent:
        now = self.clock()
        async with self.sessions.begin() as session:
            row, _ = await self._row(session, ready)
            if row is not None:
                await outbox.finish(session, row, status, now, reason, message_id)
        log.info("reply_send", status=status, reason=reason, attempts=ready.attempts)
        return "sent" if status == outbox.SENT else status  # type: ignore[return-value]

    async def _never_left(self, ready: _Ready, code: str) -> Sent:
        """The request never left: try again later, up to the attempt limit."""
        if ready.attempts >= self.limits.max_attempts:
            return await self._close(ready, outbox.FAILED, code)
        now = self.clock()
        async with self.sessions.begin() as session:
            row, lapsed = await self._row(session, ready)
            if row is not None and lapsed:  # later replies may have gone since
                await outbox.finish(session, row, outbox.FAILED, now, code)
                log.info("reply_send", status="failed", reason=code)
                return "failed"
            if row is not None:
                row.status = outbox.PENDING
                row.reason = code
                row.lease_until = None
                row.not_before = now + self.limits.retry
        log.info("reply_send", status="retry", reason=code, attempts=ready.attempts)
        return "retry"
