"""``get_order_items``: the lines of the caller's own order, for a return.

Owner-only, like returns (owner decision M3): a stranger and an unknown order id
get the same ``FORBIDDEN`` with the detail ``owner_only`` (``authz.owned_order``),
so the reply never reveals whether the order exists. Prices are left out: a
return needs the item, not what was paid.
"""

from __future__ import annotations

from pydantic import Field

from fashioncs.db import catalog as repo
from fashioncs.db.orders import order_lines
from fashioncs.tools.authz import owned_order
from fashioncs.tools.base import Ok, Schema, ToolContext, ToolKind, ok, tool
from fashioncs.tools.fields import OrderId

MAX_ITEMS = 20


class OrderItemsInput(Schema):
    order_id: OrderId


class OrderItem(Schema):
    sku: str
    product: str
    size: str
    color: str
    qty: int


class OrderItems(Schema):
    order_id: str
    status: str
    items: tuple[OrderItem, ...] = Field(max_length=MAX_ITEMS)


@tool("get_order_items", ToolKind.READ, OrderItemsInput, OrderItems)
async def get_order_items(inp: OrderItemsInput, ctx: ToolContext) -> Ok[OrderItems]:
    order = await owned_order(ctx, inp.order_id)
    items: list[OrderItem] = []
    async with ctx.sessions() as session:
        for line in (await order_lines(session, order.order_id))[:MAX_ITEMS]:
            variant = await repo.get_variant(session, line.sku)
            style = (
                await repo.get_style(session, variant.style_code)
                if variant is not None
                else None
            )
            if variant is None or style is None:
                continue  # a line whose SKU left the catalog cannot be returned here
            items.append(
                OrderItem(
                    sku=line.sku,
                    product=style.name,
                    size=variant.size,
                    color=variant.color_name,
                    qty=line.qty,
                )
            )
    result = OrderItems(
        order_id=order.order_id, status=order.status, items=tuple(items)
    )
    return ok(result, ctx, "orders")
