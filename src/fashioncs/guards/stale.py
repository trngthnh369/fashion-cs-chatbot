"""The stale-takeover sweep: a customer nobody answers is never forgotten.

Explicit release only (coordinator decision 2026-11-22) means a chat staff took
and then forgot stays silent. The sweep covers that, and never releases.

For every conversation in takeover, the anchor is the oldest customer turn from
``takeover_seq`` on with no staff turn after it. The message that caused the
handoff counts: the bot's acknowledgement is not an answer. Past
``stale_after`` the sweep raises ``takeover_stale`` (normal priority); past
``escalate_after``, ``takeover_escalated`` (high).

Each level is raised once per (conversation, anchor seq), whatever its
acknowledgement, under the conversation row lock, so two sweeps running at once
raise it once. Both levels share the page's ``stale`` alert budget; a capped
alert is not recorded, so a later sweep raises it once the window frees. A chat
the abuse guard silenced (source ``guard``) is not swept.

A staff take counts from the newest customer message at that moment, even one
the bot already answered: staff who take a chat on purpose answer or release it.
The sweep runs on the injected clock, so a scheduler (Phase 6) or a test drives it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.guards import oldest_unanswered, taken_conversations
from fashioncs.db.operations import (
    TAKEOVER_GUARD,
    AlertKind,
    NewAlert,
    add_alert,
    alert_raised_since,
    conversation_for_update,
)
from fashioncs.guards.pre import GuardLimits

log = structlog.get_logger(__name__)

EVER = datetime(2000, 1, 1, tzinfo=UTC)
# A takeover from before migration 0010 has no start: every customer turn counts.
NO_FLOOR = 1


@dataclass
class SweepResult:
    checked: int = 0
    stale: int = 0
    escalated: int = 0
    capped: int = 0


def _levels(limits: GuardLimits) -> tuple[tuple[AlertKind, timedelta, str], ...]:
    return (
        (AlertKind.TAKEOVER_STALE, limits.stale_after, "normal"),
        (AlertKind.TAKEOVER_ESCALATED, limits.escalate_after, "high"),
    )


async def _sweep_one(
    session: AsyncSession,
    conversation_id: str,
    now: datetime,
    limits: GuardLimits,
    result: SweepResult,
) -> None:
    row = await conversation_for_update(session, conversation_id)
    if row is None or not row.takeover:  # released since the list was read
        return
    if row.takeover_source == TAKEOVER_GUARD:
        # The abuse guard silenced it on purpose and staff already have its
        # ``abuse_flagged`` alert: no customer is waiting there, and many fake
        # identities must not turn into a flood of stale alerts.
        return
    result.checked += 1
    floor = row.takeover_seq if row.takeover_seq is not None else NO_FLOOR
    anchor = await oldest_unanswered(session, conversation_id, floor)
    if anchor is None:
        return
    waited = now - anchor.created_at
    for kind, after, priority in _levels(limits):
        if waited < after:
            continue
        seen = await alert_raised_since(
            session, kind, conversation_id, EVER, failures=anchor.seq
        )
        if seen:
            continue
        alert = NewAlert(
            kind,
            conversation_id,
            conversation_id,
            row.page_id,
            failures=anchor.seq,
            priority=priority,
        )
        status = await add_alert(session, alert, now, limits.alert_cap)
        if status == "capped":
            result.capped += 1
        elif kind is AlertKind.TAKEOVER_STALE:
            result.stale += 1
        else:
            result.escalated += 1


async def sweep(
    sessions: async_sessionmaker[AsyncSession], now: datetime, limits: GuardLimits
) -> SweepResult:
    """Re-alert and escalate unanswered taken-over chats; idempotent per anchor."""
    async with sessions() as session:
        ids = await taken_conversations(session)
    result = SweepResult()
    for conversation_id in ids:
        # One transaction per conversation: one slow chat never holds the rest.
        async with sessions.begin() as session:
            await _sweep_one(session, conversation_id, now, limits, result)
    log.info(
        "takeover_sweep",
        checked=result.checked,
        stale=result.stale,
        escalated=result.escalated,
        capped=result.capped,
    )
    return result
