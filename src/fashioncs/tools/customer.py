"""``get_customer``: the customer behind the verified caller, masked.

The input has no fields at all: the customer is resolved only from the verified
channel identity, so a phone number typed in a message can never select another
customer (unknown fields are rejected as ``INVALID_INPUT``).
"""

from __future__ import annotations

from datetime import datetime

from fashioncs.tools.authz import caller_customer
from fashioncs.tools.base import (
    ErrorCode,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ok,
    tool,
)


class GetCustomerInput(Schema):
    pass


class CustomerInfo(Schema):
    customer_id: str
    display_name: str
    masked_phone: str
    tier: str
    order_count: int
    lifetime_value: int
    vip: bool
    last_order_at: datetime | None


@tool("get_customer", ToolKind.READ, GetCustomerInput, CustomerInfo)
async def get_customer(inp: GetCustomerInput, ctx: ToolContext) -> Ok[CustomerInfo]:
    async with ctx.sessions() as session:
        customer = await caller_customer(session, ctx)
    if customer is None:
        raise ToolError(ErrorCode.NOT_FOUND, "no customer record for this caller")
    info = CustomerInfo(
        customer_id=customer.customer_id,
        display_name=customer.display_name,
        masked_phone=customer.masked_phone,
        tier=customer.tier,
        order_count=customer.order_count,
        lifetime_value=customer.lifetime_value_vnd,
        vip=customer.vip,
        last_order_at=customer.last_order_at,
    )
    return ok(info, ctx, "customers")
