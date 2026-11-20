"""``check_stock``: stock status of one SKU per store and online.

The bot speaks of stock only through ``status``; an exact quantity is included
only up to the display cap, so large inventories are never revealed.
"""

from __future__ import annotations

from enum import StrEnum

from fashioncs.db import catalog as repo
from fashioncs.tools.base import (
    ErrorCode,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ToolLimits,
    tool,
)
from fashioncs.tools.fields import Code

ONLINE_KIND = "warehouse"


class StockStatus(StrEnum):
    IN_STOCK = "in_stock"
    LOW = "low"
    OUT = "out"


def stock_status(qty: int, limits: ToolLimits) -> StockStatus:
    if qty <= 0:
        return StockStatus.OUT
    if qty <= limits.stock_low_max:
        return StockStatus.LOW
    return StockStatus.IN_STOCK


def shown_qty(qty: int, limits: ToolLimits) -> int | None:
    return qty if 0 < qty <= limits.stock_display_cap else None


class CheckStockInput(Schema):
    sku: Code
    location: Code | None = None


class LocationStock(Schema):
    location: str
    name: str
    status: StockStatus
    qty: int | None


class StockInfo(Schema):
    sku: str
    by_location: tuple[LocationStock, ...]
    online_status: StockStatus


@tool("check_stock", ToolKind.READ, CheckStockInput, StockInfo)
async def check_stock(inp: CheckStockInput, ctx: ToolContext) -> Ok[StockInfo]:
    async with ctx.sessions() as session:
        if await repo.get_variant(session, inp.sku) is None:
            raise ToolError(ErrorCode.NOT_FOUND, "no such SKU")
        places = await repo.locations(session)
        rows = {r.location_code: r for r in await repo.stock_rows(session, [inp.sku])}
    stores = [p for p in places if p.kind != ONLINE_KIND]
    online = [p for p in places if p.kind == ONLINE_KIND]
    if inp.location is not None:
        stores = [p for p in stores if p.location_code == inp.location]
        if not stores:
            raise ToolError(ErrorCode.INVALID_INPUT, "unknown store location")
    limits = ctx.limits

    def qty_at(code: str) -> int:
        row = rows.get(code)
        return row.qty if row is not None else 0

    online_qty = sum(qty_at(p.location_code) for p in online)
    used = [
        rows[p.location_code] for p in (*stores, *online) if p.location_code in rows
    ]
    as_of = max((r.updated_at for r in used), default=ctx.now())
    info = StockInfo(
        sku=inp.sku,
        by_location=tuple(
            LocationStock(
                location=p.location_code,
                name=p.name,
                status=stock_status(qty_at(p.location_code), limits),
                qty=shown_qty(qty_at(p.location_code), limits),
            )
            for p in stores
        ),
        online_status=stock_status(online_qty, limits),
    )
    return Ok(data=info, as_of=as_of, source="stock")
