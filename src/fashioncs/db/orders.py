"""Order reads: the order, its lines and its timeline."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import Order, OrderEvent, OrderLine


async def get_order(session: AsyncSession, order_id: str) -> Order | None:
    return await session.get(Order, order_id)


async def order_lines(session: AsyncSession, order_id: str) -> list[OrderLine]:
    rows = await session.scalars(
        select(OrderLine)
        .where(OrderLine.order_id == order_id)
        .order_by(OrderLine.line_no)
    )
    return list(rows)


async def order_events(session: AsyncSession, order_id: str) -> list[OrderEvent]:
    rows = await session.scalars(
        select(OrderEvent)
        .where(OrderEvent.order_id == order_id)
        .order_by(OrderEvent.at, OrderEvent.event_id)
    )
    return list(rows)
