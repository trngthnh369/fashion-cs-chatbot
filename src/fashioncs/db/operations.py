"""Bot-written state: conversations, drafts, returns, tickets, lookups and alerts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sqlalchemy import func, select, text, update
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


ALERT_OPEN = "open"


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
    await session.execute(
        update(Conversation)
        .where(Conversation.conversation_id == conversation_id)
        .values(takeover=True, takeover_at=at, updated_at=at)
    )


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
