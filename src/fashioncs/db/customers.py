"""Customer lookups: only the verified channel identity resolves a turn's customer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import Customer

if TYPE_CHECKING:
    from fashioncs.tools.base import VerifiedCaller

# Channels whose user id is a Messenger page-scoped id (the simulator replays them).
SIMULATOR_CHANNEL = "simulator"
PSID_CHANNELS = frozenset({"messenger", SIMULATOR_CHANNEL})


async def customer_for_caller(
    session: AsyncSession, caller: VerifiedCaller, app_mode: str
) -> Customer | None:
    """The customer behind the verified channel identity, if known.

    The simulator channel replays Messenger ids; it never resolves a customer in
    prod, where only a verified Messenger caller can.
    """
    if caller.channel not in PSID_CHANNELS:
        return None
    if caller.channel == SIMULATOR_CHANNEL and app_mode == "prod":
        return None
    return await session.scalar(
        select(Customer).where(Customer.messenger_psid == caller.channel_user_id)
    )


async def customer_id_by_phone(session: AsyncSession, phone: str) -> str | None:
    """Internal de-duplication of a draft's buyer for staff.

    Never surfaced to the model or the customer and never used for VIP routing or
    authorization: anyone can type someone else's phone number.
    """
    return await session.scalar(
        select(Customer.customer_id).where(Customer.phone == phone)
    )
