"""Reads and writes of the pre-guards, the kill switch and the stale-takeover sweep.

Every query here returns ids, counts and instants only: no message text leaves
the turns table through this module.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import (
    BotSwitch,
    Conversation,
    GuardEvent,
    HandoffTicket,
    Turn,
)
from fashioncs.db.operations import INBOUND_ROLE, STAFF_ROLE

GLOBAL_SCOPE = "global"
PAGE_SCOPE_PREFIX = "page:"


class Guard(StrEnum):
    KILL_SWITCH = "kill_switch"
    WINDOW = "window"
    ABUSE = "abuse"
    RATE_LIMIT = "rate_limit"
    VIP = "vip"
    INJECTION = "injection"


class GuardAction(StrEnum):
    SILENCE = "silence"
    TEMPLATE = "template"
    HANDOFF = "handoff"
    FLAG = "flag"  # the turn runs, flagged (no tool loop)
    LOG = "log"  # the turn runs; only recorded


def page_scope(page_id: str) -> str:
    return PAGE_SCOPE_PREFIX + page_id


# --- kill switch ---------------------------------------------------------------------


async def bot_disabled(session: AsyncSession, page_id: str) -> bool:
    """Whether the kill switch is on, globally or for this page."""
    found = await session.scalar(
        select(BotSwitch.scope)
        .where(
            BotSwitch.scope.in_((GLOBAL_SCOPE, page_scope(page_id))),
            BotSwitch.disabled.is_(True),
        )
        .limit(1)
    )
    return found is not None


async def set_switch(
    session: AsyncSession, scope: str, disabled: bool, by: str, at: datetime
) -> None:
    statement = insert(BotSwitch).values(
        scope=scope, disabled=disabled, changed_by=by, changed_at=at
    )
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=["scope"],
            set_={"disabled": disabled, "changed_by": by, "changed_at": at},
        )
    )


async def switches(session: AsyncSession) -> list[BotSwitch]:
    rows = await session.scalars(select(BotSwitch).order_by(BotSwitch.scope))
    return list(rows)


# --- guard events --------------------------------------------------------------------


async def record_guard(
    session: AsyncSession,
    conversation_id: str,
    page_id: str,
    inbound_seq: int,
    guard: Guard,
    action: GuardAction,
    at: datetime,
) -> bool:
    """One row per (conversation, message, guard); False for a redelivery."""
    result = await session.execute(
        insert(GuardEvent)
        .values(
            conversation_id=conversation_id,
            page_id=page_id,
            inbound_seq=inbound_seq,
            guard=guard.value,
            action=action.value,
            at=at,
        )
        .on_conflict_do_nothing(
            index_elements=["conversation_id", "inbound_seq", "guard"]
        )
        .returning(GuardEvent.event_id)
    )
    return result.scalar_one_or_none() is not None


async def earlier_guard_events(
    session: AsyncSession,
    conversation_id: str,
    guard: Guard,
    before_seq: int,
    since: datetime,
) -> int:
    """Firings of ``guard`` in the window on messages before ``before_seq``.

    Excluding the message itself keeps a redelivery's decision the same.
    """
    value = await session.scalar(
        select(func.count()).where(
            GuardEvent.conversation_id == conversation_id,
            GuardEvent.guard == guard.value,
            GuardEvent.inbound_seq < before_seq,
            GuardEvent.at >= since,
        )
    )
    return int(value or 0)


# --- turn facts ----------------------------------------------------------------------


async def customer_turns_since(
    session: AsyncSession, conversation_id: str, since: datetime, up_to_seq: int
) -> int:
    value = await session.scalar(
        select(func.count()).where(
            Turn.conversation_id == conversation_id,
            Turn.role == INBOUND_ROLE,
            Turn.seq <= up_to_seq,
            Turn.created_at >= since,
        )
    )
    return int(value or 0)


async def newest_customer_at(
    session: AsyncSession, conversation_id: str
) -> datetime | None:
    """When the newest customer message was received (the window's anchor)."""
    return await session.scalar(
        select(Turn.created_at)
        .where(Turn.conversation_id == conversation_id, Turn.role == INBOUND_ROLE)
        .order_by(Turn.seq.desc())
        .limit(1)
    )


async def ticket_since(
    session: AsyncSession, conversation_id: str, reason: str, since: datetime
) -> bool:
    found = await session.scalar(
        select(HandoffTicket.ticket_id)
        .where(
            HandoffTicket.conversation_id == conversation_id,
            HandoffTicket.reason == reason,
            HandoffTicket.created_at >= since,
        )
        .limit(1)
    )
    return found is not None


async def page_tickets_since(
    session: AsyncSession, page_id: str, reason: str, since: datetime
) -> int:
    """Tickets of one reason on a page in the window, across every identity."""
    value = await session.scalar(
        select(func.count())
        .select_from(HandoffTicket)
        .join(
            Conversation,
            Conversation.conversation_id == HandoffTicket.conversation_id,
        )
        .where(
            Conversation.page_id == page_id,
            HandoffTicket.reason == reason,
            HandoffTicket.created_at >= since,
        )
    )
    return int(value or 0)


# --- stale takeover ------------------------------------------------------------------


async def taken_conversations(session: AsyncSession) -> list[str]:
    rows = await session.scalars(
        select(Conversation.conversation_id)
        .where(Conversation.takeover.is_(True))
        .order_by(Conversation.conversation_id)
    )
    return list(rows)


async def oldest_unanswered(
    session: AsyncSession, conversation_id: str, floor_seq: int
) -> Turn | None:
    """The oldest customer turn from ``floor_seq`` on with no staff turn after it.

    The bot's own acknowledgement is not an answer: only a staff turn is.
    """
    answered = await session.scalar(
        select(func.coalesce(func.max(Turn.seq), 0)).where(
            Turn.conversation_id == conversation_id, Turn.role == STAFF_ROLE
        )
    )
    after = max(floor_seq, int(answered or 0) + 1)
    return await session.scalar(
        select(Turn)
        .where(
            Turn.conversation_id == conversation_id,
            Turn.role == INBOUND_ROLE,
            Turn.seq >= after,
        )
        .order_by(Turn.seq)
        .limit(1)
    )
