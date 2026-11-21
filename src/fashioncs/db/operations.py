"""Bot-written state: conversations, drafts, returns, tickets, lookups and alerts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sqlalchemy import case, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import (
    Conversation,
    DraftOrder,
    HandoffTicket,
    OrderLookupAttempt,
    ReturnRequest,
    StaffAlert,
    Turn,
)

# Turn role of a customer message; the inbound high-water mark is its max seq.
# Writer contract (Phase 6): whoever inserts an inbound turn must hold the
# conversation row lock (SELECT ... FOR UPDATE) in the same transaction. Write
# tools take that lock before reading the mark, so no message can land between
# their commit-point check and their commit.
INBOUND_ROLE = "customer"


class LookupOutcome(StrEnum):
    OK = "ok"
    WRONG = "wrong"  # counts towards the requester's limit and the staff alerts


class AlertKind(StrEnum):
    REQUESTER_FAILURES = "requester_verification_failures"
    ORDER_FAILURES = "order_verification_failures"
    PAGE_FAILURES = "page_verification_failures"
    HANDOFF_OPENED = "handoff_opened"
    HANDOFF_FAILED = "handoff_failed"


ALERT_OPEN = "open"
ALERT_ACKED = "acked"
TAKEOVER_HANDOFF = "handoff"
TAKEOVER_STAFF = "staff"


async def conversation_for_update(
    session: AsyncSession, conversation_id: str
) -> Conversation | None:
    """Lock the conversation row: write tools serialise on it at their commit point."""
    return await session.scalar(
        select(Conversation)
        .where(Conversation.conversation_id == conversation_id)
        .with_for_update()
    )


async def inbound_high_water_mark(session: AsyncSession, conversation_id: str) -> int:
    """Highest seq of a customer message in the conversation (0 when none)."""
    value = await session.scalar(
        select(func.coalesce(func.max(Turn.seq), 0)).where(
            Turn.conversation_id == conversation_id, Turn.role == INBOUND_ROLE
        )
    )
    return int(value or 0)


async def draft_by_key(session: AsyncSession, key: str) -> DraftOrder | None:
    return await session.scalar(
        select(DraftOrder).where(DraftOrder.idempotency_key == key)
    )


async def get_draft(session: AsyncSession, draft_id: str) -> DraftOrder | None:
    return await session.get(DraftOrder, draft_id)


async def return_by_key(session: AsyncSession, key: str) -> ReturnRequest | None:
    return await session.scalar(
        select(ReturnRequest).where(ReturnRequest.idempotency_key == key)
    )


async def requested_return_quantities(
    session: AsyncSession, order_id: str
) -> dict[str, int]:
    """Quantity per SKU already in eligible return requests for the order."""
    rows = await session.scalars(
        select(ReturnRequest.items).where(
            ReturnRequest.order_id == order_id, ReturnRequest.eligible.is_(True)
        )
    )
    totals: dict[str, int] = {}
    for items in rows:
        for item in items:
            totals[item["sku"]] = totals.get(item["sku"], 0) + int(item["qty"])
    return totals


async def ticket_by_key(session: AsyncSession, key: str) -> HandoffTicket | None:
    return await session.scalar(
        select(HandoffTicket).where(HandoffTicket.idempotency_key == key)
    )


async def set_takeover(
    session: AsyncSession, conversation_id: str, at: datetime
) -> None:
    """The handoff tool's takeover; one already in force (staff took it) stays."""
    await session.execute(
        update(Conversation)
        .where(
            Conversation.conversation_id == conversation_id,
            Conversation.takeover.is_(False),
        )
        .values(
            takeover=True,
            takeover_at=at,
            takeover_source=TAKEOVER_HANDOFF,
            takeover_by=None,
            released_at=None,
            released_by=None,
            updated_at=at,
        )
    )


async def staff_takeover(
    session: AsyncSession, conversation_id: str, by: str, at: datetime
) -> bool:
    """Staff take the conversation; False if it does not exist.

    A takeover already in force keeps its source and time and records who now
    holds it.
    """
    row = await conversation_for_update(session, conversation_id)
    if row is None:
        return False
    if row.takeover:
        row.takeover_by = by
    else:
        row.takeover = True
        row.takeover_at = at
        row.takeover_source = TAKEOVER_STAFF
        row.takeover_by = by
        row.released_at = None
        row.released_by = None
    row.updated_at = at
    return True


async def failed_handoff_takeover(
    session: AsyncSession, conversation_id: str, inbound_seq: int, at: datetime
) -> None:
    """No ticket could be written: take the chat anyway and tell staff, once.

    Raised once per failed intent (``failures`` holds its message's seq), so a
    crash and a retry of the same intent never raise it twice.
    """
    await set_takeover(session, conversation_id, at)
    kind = AlertKind.HANDOFF_FAILED
    seen = await session.scalar(
        select(StaffAlert.alert_id)
        .where(
            StaffAlert.kind == kind.value,
            StaffAlert.conversation_id == conversation_id,
            StaffAlert.failures == inbound_seq,
        )
        .limit(1)
    )
    if seen is None:
        session.add(
            StaffAlert(
                kind=kind.value,
                subject=conversation_id,
                conversation_id=conversation_id,
                failures=inbound_seq,
                status=ALERT_OPEN,
                created_at=at,
                priority="high",
                ticket_id=None,
            )
        )


def handoff_alert(
    session: AsyncSession,
    ticket_id: str,
    conversation_id: str,
    priority: str,
    at: datetime,
) -> None:
    """The staff signal for a new ticket (never for a replay of one)."""
    session.add(
        StaffAlert(
            kind=AlertKind.HANDOFF_OPENED.value,
            subject=ticket_id,
            conversation_id=conversation_id,
            failures=0,
            status=ALERT_OPEN,
            created_at=at,
            priority=priority,
            ticket_id=ticket_id,
        )
    )


async def count_open_alerts(session: AsyncSession) -> int:
    found = await session.scalar(
        select(func.count()).where(StaffAlert.status == ALERT_OPEN)
    )
    return int(found or 0)


async def open_alerts(session: AsyncSession, limit: int) -> list[StaffAlert]:
    """Open alerts, high priority first, then oldest first."""
    rank = case(
        (StaffAlert.priority == "high", 0),
        (StaffAlert.priority == "normal", 1),
        else_=2,
    )
    rows = await session.scalars(
        select(StaffAlert)
        .where(StaffAlert.status == ALERT_OPEN)
        .order_by(rank, StaffAlert.created_at, StaffAlert.alert_id)
        .limit(limit)
    )
    return list(rows)


async def acknowledge_alert(
    session: AsyncSession, alert_id: int, by: str, at: datetime
) -> bool:
    """Mark an open alert seen by ``by``; False if no open alert has that id."""
    result = await session.execute(
        update(StaffAlert)
        .where(StaffAlert.alert_id == alert_id, StaffAlert.status == ALERT_OPEN)
        .values(status=ALERT_ACKED, acked_at=at, acked_by=by)
        .returning(StaffAlert.alert_id)
    )
    return result.scalar_one_or_none() is not None


async def lock_page_lookups(session: AsyncSession, page_id: str) -> None:
    """Serialise phone checks on one page (taken first: page, caller, order)."""
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"page_lookup:{page_id}"},
    )


async def page_failures_since(
    session: AsyncSession, page_id: str, since: datetime
) -> int:
    value = await session.scalar(
        select(func.count()).where(
            OrderLookupAttempt.page_id == page_id,
            OrderLookupAttempt.outcome == LookupOutcome.WRONG.value,
            OrderLookupAttempt.at >= since,
        )
    )
    return int(value or 0)


async def lock_caller_lookups(session: AsyncSession, caller_key: str) -> None:
    """Serialise one caller's phone checks (taken before the order lock)."""
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"caller_lookup:{caller_key}"},
    )


async def lock_order_lookups(session: AsyncSession, order_id: str) -> None:
    """Serialise phone checks on one order id until the transaction ends.

    Without it two concurrent guesses from different requesters could both miss
    the threshold of the per-order staff alert, or both raise it.
    """
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"order_lookup:{order_id}"},
    )


async def lock_order_returns(session: AsyncSession, order_id: str) -> None:
    """Serialise return decisions on one order until the transaction ends.

    The conversation row lock covers one conversation only; one customer can
    file from two conversations, and both must see each other's requests.
    """
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"order_returns:{order_id}"},
    )


async def order_failures_since(
    session: AsyncSession, order_id: str, since: datetime
) -> int:
    value = await session.scalar(
        select(func.count()).where(
            OrderLookupAttempt.order_id == order_id,
            OrderLookupAttempt.outcome == LookupOutcome.WRONG.value,
            OrderLookupAttempt.at >= since,
        )
    )
    return int(value or 0)


async def caller_failures_since(
    session: AsyncSession, caller_key: str, since: datetime
) -> int:
    value = await session.scalar(
        select(func.count()).where(
            OrderLookupAttempt.caller_key == caller_key,
            OrderLookupAttempt.outcome == LookupOutcome.WRONG.value,
            OrderLookupAttempt.at >= since,
        )
    )
    return int(value or 0)


async def caller_lookups_since(
    session: AsyncSession, caller_key: str, since: datetime
) -> int:
    value = await session.scalar(
        select(func.count()).where(
            OrderLookupAttempt.caller_key == caller_key,
            OrderLookupAttempt.at >= since,
        )
    )
    return int(value or 0)


async def record_lookup(
    session: AsyncSession,
    order_id: str,
    caller_key: str,
    page_id: str,
    outcome: LookupOutcome,
    at: datetime,
) -> None:
    session.add(
        OrderLookupAttempt(
            order_id=order_id,
            caller_key=caller_key,
            page_id=page_id,
            outcome=outcome.value,
            at=at,
        )
    )


async def alert_raised_since(
    session: AsyncSession,
    kind: AlertKind,
    subject: str,
    since: datetime,
    failures: int | None = None,
) -> bool:
    """Whether ``kind`` was raised about ``subject`` in the window (at ``failures``)."""
    query = select(StaffAlert.alert_id).where(
        StaffAlert.kind == kind.value,
        StaffAlert.subject == subject,
        StaffAlert.created_at >= since,
    )
    if failures is not None:
        query = query.where(StaffAlert.failures == failures)
    found = await session.scalar(query.limit(1))
    return found is not None


def raise_alert(
    session: AsyncSession,
    kind: AlertKind,
    subject: str,
    conversation_id: str,
    failures: int,
    at: datetime,
) -> None:
    session.add(
        StaffAlert(
            kind=kind.value,
            subject=subject,
            conversation_id=conversation_id,
            failures=failures,
            status=ALERT_OPEN,
            created_at=at,
        )
    )
