"""Bot-written state: conversations, drafts, returns, tickets, lookups and alerts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

import structlog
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

log = structlog.get_logger(__name__)

# Turn role of a customer message; the inbound high-water mark is its max seq.
# Writer contract (Phase 6): whoever inserts an inbound turn must hold the
# conversation row lock (SELECT ... FOR UPDATE) in the same transaction. Write
# tools take that lock before reading the mark, so no message can land between
# their commit-point check and their commit.
INBOUND_ROLE = "customer"
# A staff reply in the page inbox (Phase 6: recorded from the page echo).
STAFF_ROLE = "staff"


class LookupOutcome(StrEnum):
    OK = "ok"
    WRONG = "wrong"  # counts towards the requester's limit and the staff alerts


class AlertKind(StrEnum):
    REQUESTER_FAILURES = "requester_verification_failures"
    ORDER_FAILURES = "order_verification_failures"
    PAGE_FAILURES = "page_verification_failures"
    HANDOFF_OPENED = "handoff_opened"
    HANDOFF_FAILED = "handoff_failed"
    ABUSE_FLAGGED = "abuse_flagged"
    RATE_LIMITED = "rate_limited"
    TAKEOVER_STALE = "takeover_stale"
    TAKEOVER_ESCALATED = "takeover_escalated"
    ALERTS_CAPPED = "alerts_capped"
    LLM_UNAVAILABLE = "llm_unavailable"  # the model provider is failing (rows 13, 14)
    BUDGET_EXHAUSTED = "budget_exhausted"  # a page or the global budget is spent
    WRITE_HELD = "write_held"  # the LLM breaker holds confirmed writes
    COST_CAP_RETURNED = "cost_cap_returned"  # a released chat is still over its cap
    REPLAY_EXPIRED = "replay_expired"  # a refused message ran out of replays
    INBOUND_FAILED = "inbound_failed"  # a message failed every claim (a crash loop)
    REPLY_UNCONFIRMED = "reply_unconfirmed"  # a reply no echo confirmed in time
    ECHO_UNATTRIBUTED = "echo_unattributed"  # a page message naming no app


ALERT_OPEN = "open"
ALERT_ACKED = "acked"
TAKEOVER_HANDOFF = "handoff"
TAKEOVER_STAFF = "staff"
TAKEOVER_GUARD = "guard"  # the abuse guard silenced it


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
    session: AsyncSession,
    conversation_id: str,
    at: datetime,
    seq: int,
    source: str = TAKEOVER_HANDOFF,
) -> None:
    """Put the chat in takeover from ``seq`` on; one already in force stays.

    ``seq`` is the inbound high-water mark the takeover starts at: customer
    turns from there on wait for staff (the stale-takeover sweep).
    """
    await session.execute(
        update(Conversation)
        .where(
            Conversation.conversation_id == conversation_id,
            Conversation.takeover.is_(False),
        )
        .values(
            takeover=True,
            takeover_at=at,
            takeover_source=source,
            takeover_seq=seq,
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

    A takeover already in force keeps its source, time and start, and records
    who now holds it.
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
        row.takeover_seq = await inbound_high_water_mark(session, conversation_id)
        row.takeover_by = by
        row.released_at = None
        row.released_by = None
    row.updated_at = at
    return True


async def failed_handoff_takeover(
    session: AsyncSession,
    conversation_id: str,
    inbound_seq: int,
    at: datetime,
    cap: AlertCap,
) -> None:
    """No ticket could be written: take the chat anyway and tell staff, once.

    Raised once per failed intent (``failures`` holds its message's seq), so a
    crash and a retry of the same intent never raise it twice; never capped.
    """
    row = await conversation_for_update(session, conversation_id)
    if row is None:  # pragma: no cover - the runner stored a message in it
        raise RuntimeError("conversation vanished")
    await set_takeover(session, conversation_id, at, inbound_seq)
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
        alert = NewAlert(
            kind,
            conversation_id,
            conversation_id,
            row.page_id,
            failures=inbound_seq,
            priority="high",
        )
        await add_alert(session, alert, at, cap)


# --- the one way an alert is written: under per-page budgets -----------------------


class AlertBudget(StrEnum):
    """Alerts are budgeted per page in classes, so one class cannot starve another.

    A flood of guard alerts (fake identities being abusive or fast) can never
    use up the budget real handoffs need, and stale-takeover alerts have their
    own budget too.
    """

    HANDOFF = "handoff"  # tickets and phone-verification failures
    GUARD = "guard"  # abuse and rate-limit flags
    STALE = "stale"  # the sweep's first level
    ESCALATION = "escalation"  # the sweep's second level: never starved by the first


BUDGET_OF: dict[AlertKind, AlertBudget] = {
    AlertKind.REQUESTER_FAILURES: AlertBudget.HANDOFF,
    AlertKind.ORDER_FAILURES: AlertBudget.HANDOFF,
    AlertKind.PAGE_FAILURES: AlertBudget.HANDOFF,
    AlertKind.HANDOFF_OPENED: AlertBudget.HANDOFF,
    AlertKind.COST_CAP_RETURNED: AlertBudget.HANDOFF,
    AlertKind.ABUSE_FLAGGED: AlertBudget.GUARD,
    AlertKind.RATE_LIMITED: AlertBudget.GUARD,
    AlertKind.TAKEOVER_STALE: AlertBudget.STALE,
    AlertKind.TAKEOVER_ESCALATED: AlertBudget.ESCALATION,
}
# Never capped: a customer left without any ticket, the cap markers, and the
# outage, budget, held-write and queue alerts (each raised once per scope and
# window by its caller, counting the messages it stands for).
UNCAPPED = frozenset(
    {
        AlertKind.HANDOFF_FAILED,
        AlertKind.ALERTS_CAPPED,
        AlertKind.LLM_UNAVAILABLE,
        AlertKind.BUDGET_EXHAUSTED,
        AlertKind.WRITE_HELD,
        AlertKind.REPLAY_EXPIRED,
        AlertKind.INBOUND_FAILED,
        AlertKind.REPLY_UNCONFIRMED,
        AlertKind.ECHO_UNATTRIBUTED,
    }
)
GLOBAL_ALERT_KEY = "global"  # the lock key of an alert about no single page


@dataclass(frozen=True, slots=True)
class AlertCap:
    """Per page and ``window``: the most alerts each budget class may raise.

    Escalations get a budget of the same size as stale alerts, of their own.
    """

    handoff: int
    guard: int
    stale: int
    window: timedelta

    def of(self, budget: AlertBudget) -> int:
        return {
            AlertBudget.HANDOFF: self.handoff,
            AlertBudget.GUARD: self.guard,
            AlertBudget.STALE: self.stale,
            AlertBudget.ESCALATION: self.stale,
        }[budget]


@dataclass(frozen=True, slots=True)
class NewAlert:
    kind: AlertKind
    subject: str
    conversation_id: str
    page_id: str | None  # None: about no single page (the global budget)
    failures: int = 0
    priority: str = "normal"
    ticket_id: str | None = None


AlertStatus = Literal["raised", "capped"]


async def lock_page_alerts(session: AsyncSession, page_id: str | None) -> None:
    """Serialise alerts on one page; taken after the conversation row lock."""
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"page_alerts:{page_id or GLOBAL_ALERT_KEY}"},
    )


async def budget_used_since(
    session: AsyncSession, page_id: str, budget: AlertBudget, since: datetime
) -> int:
    kinds = [k.value for k, b in BUDGET_OF.items() if b is budget]
    value = await session.scalar(
        select(func.count()).where(
            StaffAlert.page_id == page_id,
            StaffAlert.created_at >= since,
            StaffAlert.kind.in_(kinds),
        )
    )
    return int(value or 0)


def _exempt(alert: NewAlert) -> bool:
    # A high-priority ticket (a VIP, a complaint under the complaint limit) is
    # never held back by the cap: only the complaint limit collapses it.
    return alert.kind is AlertKind.HANDOFF_OPENED and alert.priority == "high"


async def add_alert(
    session: AsyncSession,
    alert: NewAlert,
    at: datetime,
    cap: AlertCap,
    *,
    collapse: bool = False,
) -> AlertStatus:
    """Write ``alert`` unless its budget class is spent (``collapse``: it is anyway).

    A capped alert is not written. The page's open ``alerts_capped`` marker for
    that class counts it in ``failures`` (held-back attempts: the sweep retries a
    held-back stale alert on every run, so there it counts runs, not chats);
    once staff acknowledge the marker, the next overflow opens a new one, so
    overflow is never silent. Callers treat ``capped`` as notified.
    """
    await lock_page_alerts(session, alert.page_id)
    if alert.kind not in UNCAPPED:
        if alert.page_id is None:  # pragma: no cover - only uncapped kinds lack one
            raise ValueError(f"{alert.kind.value} needs a page")
        budget = BUDGET_OF[alert.kind]
        since = at - cap.window
        spent = not _exempt(alert) and await budget_used_since(
            session, alert.page_id, budget, since
        ) >= cap.of(budget)
        if collapse or spent:
            await _cap_marker(session, alert, budget, at)
            log.warning("alert_capped", kind=alert.kind.value, collapsed=collapse)
            return "capped"
    session.add(
        StaffAlert(
            kind=alert.kind.value,
            subject=alert.subject,
            conversation_id=alert.conversation_id,
            page_id=alert.page_id,
            failures=alert.failures,
            status=ALERT_OPEN,
            created_at=at,
            priority=alert.priority,
            ticket_id=alert.ticket_id,
        )
    )
    await session.flush()
    return "raised"


async def _cap_marker(
    session: AsyncSession, alert: NewAlert, budget: AlertBudget, at: datetime
) -> None:
    """One open marker per page and budget class, counting what it held back."""
    kind = AlertKind.ALERTS_CAPPED
    marker = await session.scalar(
        select(StaffAlert)
        .where(
            StaffAlert.kind == kind.value,
            StaffAlert.page_id == alert.page_id,
            StaffAlert.subject == budget.value,
            StaffAlert.status == ALERT_OPEN,
        )
        .with_for_update()
        .limit(1)
    )
    if marker is not None:
        marker.failures = marker.failures + 1
        return
    session.add(
        StaffAlert(
            kind=kind.value,
            subject=budget.value,
            conversation_id=alert.conversation_id,
            page_id=alert.page_id,
            failures=1,
            status=ALERT_OPEN,
            created_at=at,
            priority="high",
            ticket_id=None,
        )
    )
    await session.flush()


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


async def alert_once(
    session: AsyncSession,
    alert: NewAlert,
    since: datetime,
    at: datetime,
    cap: AlertCap,
    *,
    count: int = 1,
    open_only: bool = False,
) -> bool:
    """Raise ``alert`` once per subject since ``since``; later calls count on it.

    The outage and budget alerts: one per scope and window, however many
    messages run into the same failure; ``failures`` counts those messages
    (``count`` at a time), so staff see how many customers the one alert
    stands for. Locked like every alert, so two workers raise it once.

    ``open_only``: count only onto an alert staff have not acknowledged yet;
    after an ack the next one is a new alert. For an alert that stands for
    customers who may have no answer, an ack must not swallow later ones.
    """
    await lock_page_alerts(session, alert.page_id)
    query = select(StaffAlert).where(
        StaffAlert.kind == alert.kind.value,
        StaffAlert.subject == alert.subject,
        StaffAlert.created_at >= since,
    )
    if open_only:
        query = query.where(StaffAlert.status == ALERT_OPEN)
    seen = await session.scalar(query.order_by(StaffAlert.alert_id).limit(1))
    if seen is not None:
        seen.failures = seen.failures + count
        return False
    await add_alert(session, replace(alert, failures=count), at, cap)
    return True
