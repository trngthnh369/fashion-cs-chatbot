"""What staff see when a model call fails or a write is held (Phase 5 slice 3).

The runner decides what the customer is told; these helpers write the staff
side, each in one transaction and under the same locks as every other alert
(the conversation row first, the page alert lock last):

- ``page_alert``: one high-priority alert per page and alert window, counting
  the messages it stands for (the outage, a write the breaker holds).
- ``budget_alert``: the same for a spent page or global budget.
- ``cap_ticket_back``: a chat over its conversation cap after a release goes
  back to takeover on its open cap ticket of the window, so one conversation
  never opens a ticket per message; the re-alert is capped like any handoff
  alert, and raised at most once per ticket and window.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.budget import window_start
from fashioncs.db.models import HandoffTicket
from fashioncs.db.operations import (
    AlertCap,
    AlertKind,
    NewAlert,
    alert_once,
    conversation_for_update,
    set_takeover,
)
from fashioncs.engine.run_types import Loaded
from fashioncs.llm.budget import GLOBAL_SCOPE
from fashioncs.tools.handoff import OPEN, HandoffReason

Sessions = async_sessionmaker[AsyncSession]


async def page_alert(
    sessions: Sessions, kind: AlertKind, loaded: Loaded, cap: AlertCap, now: datetime
) -> None:
    """One ``kind`` alert per page and alert window; later messages count on it."""
    alert = NewAlert(
        kind, loaded.page_id, loaded.conversation_id, loaded.page_id, priority="high"
    )
    async with sessions.begin() as session:
        await alert_once(session, alert, window_start(now, cap.window), now, cap)


async def budget_alert(
    sessions: Sessions,
    scope: str,
    loaded: Loaded,
    window: timedelta,
    cap: AlertCap,
    now: datetime,
) -> None:
    """One ``budget_exhausted`` alert per spent scope (a page or global) and window."""
    page = None if scope == GLOBAL_SCOPE else loaded.page_id
    alert = NewAlert(
        AlertKind.BUDGET_EXHAUSTED,
        page or GLOBAL_SCOPE,  # fits the subject column: a page id or "global"
        loaded.conversation_id,
        page,
        priority="high",
    )
    async with sessions.begin() as session:
        await alert_once(session, alert, window_start(now, window), now, cap)


async def cap_ticket_back(
    sessions: Sessions,
    loaded: Loaded,
    window: timedelta,
    cap: AlertCap,
    now: datetime,
) -> str | None:
    """The open cost-cap ticket of this window, its chat taken again; or None.

    None: no such ticket, so the caller opens one through the commit protocol.
    The window is the conversation budget's, so the cap and its ticket roll
    over together.
    """
    since = window_start(now, window)
    conv = loaded.conversation_id
    async with sessions.begin() as session:
        await conversation_for_update(session, conv)
        ticket = await session.scalar(
            select(HandoffTicket.ticket_id)
            .where(
                HandoffTicket.conversation_id == conv,
                HandoffTicket.reason == HandoffReason.COST_CAP.value,
                HandoffTicket.status == OPEN,
                HandoffTicket.created_at >= since,
            )
            .order_by(HandoffTicket.created_at.desc())
            .limit(1)
        )
        if ticket is None:
            return None
        await set_takeover(session, conv, now, loaded.seq)
        alert = NewAlert(AlertKind.COST_CAP_RETURNED, ticket, conv, loaded.page_id)
        await alert_once(session, alert, since, now, cap)
    return ticket
