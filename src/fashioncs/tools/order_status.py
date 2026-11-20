"""``get_order_status``: status and timeline of an order the caller may see."""

from __future__ import annotations

from datetime import date, datetime

from fashioncs.db.orders import order_events
from fashioncs.tools.authz import authorized_order
from fashioncs.tools.base import Ok, Schema, ToolContext, ToolKind, ok, tool
from fashioncs.tools.fields import OrderId, PhoneLast4


class OrderStatusInput(Schema):
    order_id: OrderId
    phone_last4: PhoneLast4 | None = None


class TimelineEvent(Schema):
    event: str
    at: datetime


class OrderStatus(Schema):
    order_id: str
    status: str
    timeline: tuple[TimelineEvent, ...]
    carrier: str | None
    tracking_code: str | None
    eta: date | None


@tool(
    "get_order_status",
    ToolKind.READ,
    OrderStatusInput,
    OrderStatus,
    secret_fields=frozenset({"phone_last4"}),
)
async def get_order_status(inp: OrderStatusInput, ctx: ToolContext) -> Ok[OrderStatus]:
    order = await authorized_order(ctx, inp.order_id, inp.phone_last4)
    async with ctx.sessions() as session:
        events = await order_events(session, order.order_id)
    info = OrderStatus(
        order_id=order.order_id,
        status=order.status,
        timeline=tuple(TimelineEvent(event=e.event, at=e.at) for e in events),
        carrier=order.carrier,
        tracking_code=order.tracking_code,
        eta=order.eta,
    )
    return ok(info, ctx, "orders")
