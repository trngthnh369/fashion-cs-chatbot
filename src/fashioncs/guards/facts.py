"""What the pre-guards read for one message: counts and the VIP check, no text."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.customers import customer_for_caller
from fashioncs.db.guards import (
    Guard,
    customer_turns_since,
    earlier_guard_events,
    ticket_since,
)
from fashioncs.guards.pre import GuardFacts, GuardLimits, Vip
from fashioncs.tools.base import ToolContext
from fashioncs.tools.handoff import HandoffReason


async def _vip(
    session: AsyncSession,
    ctx: ToolContext,
    conversation_id: str,
    limits: GuardLimits,
    now: datetime,
) -> Vip | None:
    """A VIP not handed off within the cooldown, from the verified identity only.

    Never from a phone number typed in a message: anyone can type one.
    """
    customer = await customer_for_caller(session, ctx.caller, ctx.app_mode)
    if customer is None or not customer.vip:
        return None
    since = now - limits.vip_cooldown
    if await ticket_since(session, conversation_id, HandoffReason.VIP.value, since):
        return None
    return Vip(customer.customer_id, customer.tier)


async def load_facts(
    sessions: async_sessionmaker[AsyncSession],
    ctx: ToolContext,
    seq: int,
    newest_customer_at: datetime,
    intent_pending: bool,
    limits: GuardLimits,
    now: datetime,
) -> GuardFacts:
    """The facts ``guards.pre.evaluate`` decides on, for message ``seq``."""
    conv = ctx.conversation_id
    async with sessions() as session:
        turns = await customer_turns_since(session, conv, now - limits.rate_window, seq)
        rate = await earlier_guard_events(
            session, conv, Guard.RATE_LIMIT, seq, now - limits.rate_window
        )
        abuse = await earlier_guard_events(
            session, conv, Guard.ABUSE, seq, now - limits.abuse_window
        )
        vip = await _vip(session, ctx, conv, limits, now)
    return GuardFacts(
        newest_customer_at=newest_customer_at,
        turns_in_rate_window=turns,
        earlier_rate_events=rate,
        earlier_abuse_strikes=abuse,
        vip=vip,
        intent_pending=intent_pending,
    )
