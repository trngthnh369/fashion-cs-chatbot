"""A fired pre-guard's row and its side effects, in one transaction.

An abuse escalation takes the chat (source ``guard``) and raises one
``abuse_flagged`` alert; the first message over the rate limit raises one
``rate_limited`` alert. A redelivery finds its row and raises nothing, but still
takes the chat: a crash before the commit left nothing done.
"""

from __future__ import annotations

from datetime import datetime

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.guards import Guard, record_guard
from fashioncs.db.operations import (
    TAKEOVER_GUARD,
    AlertCap,
    AlertKind,
    NewAlert,
    add_alert,
    conversation_for_update,
    set_takeover,
)
from fashioncs.guards.pre import Fired

log = structlog.get_logger(__name__)


async def record_fired(
    sessions: async_sessionmaker[AsyncSession],
    fired: Fired,
    conversation_id: str,
    page_id: str,
    seq: int,
    cap: AlertCap,
    now: datetime,
) -> None:
    conv = conversation_id
    escalated_abuse = fired.guard is Guard.ABUSE and fired.escalate
    async with sessions.begin() as session:
        if escalated_abuse:
            # The conversation row lock first, the page alert lock last.
            await conversation_for_update(session, conv)
        new = await record_guard(
            session, conv, page_id, seq, fired.guard, fired.action, now
        )
        alert: AlertKind | None = None
        if escalated_abuse:
            await set_takeover(session, conv, now, seq, TAKEOVER_GUARD)
            alert = AlertKind.ABUSE_FLAGGED
        elif fired.guard is Guard.RATE_LIMIT and fired.escalate:
            alert = AlertKind.RATE_LIMITED
        if alert is not None and new:
            raised = NewAlert(alert, conv, conv, page_id, failures=seq)
            await add_alert(session, raised, now, cap)
    log.info(
        "guard_fired",
        guard=fired.guard.value,
        action=fired.action.value,
        conversation_id=conv,
        inbound_seq=seq,
        new=new,
    )
