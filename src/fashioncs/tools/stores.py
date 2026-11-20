"""``get_store_info``: store addresses, hours and phone (business data, not PII)."""

from __future__ import annotations

from pydantic import Field

from fashioncs.db import catalog as repo
from fashioncs.domain.geo import canonical_city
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
from fashioncs.tools.fields import Code

STORE_KIND = "store"


class StoreInfoInput(Schema):
    store_id: Code | None = None
    city: str | None = Field(default=None, min_length=1, max_length=64)


class StoreInfo(Schema):
    store_id: str
    name: str
    address: str
    city: str
    hours: str | None
    phone: str


class StoreList(Schema):
    stores: tuple[StoreInfo, ...]


@tool("get_store_info", ToolKind.READ, StoreInfoInput, StoreList)
async def get_store_info(inp: StoreInfoInput, ctx: ToolContext) -> Ok[StoreList]:
    async with ctx.sessions() as session:
        stores = await repo.locations(session, STORE_KIND)
    if inp.store_id is not None:
        stores = [s for s in stores if s.location_code == inp.store_id]
        if not stores:
            raise ToolError(ErrorCode.NOT_FOUND, "no such store")
    if inp.city is not None:
        city = canonical_city(inp.city, {s.city for s in stores})
        stores = [s for s in stores if s.city == city]
    result = StoreList(
        stores=tuple(
            StoreInfo(
                store_id=s.location_code,
                name=s.name,
                address=f"{s.street}, {s.ward}, {s.city}",
                city=s.city,
                hours=s.hours,
                phone=s.phone,
            )
            for s in stores
        )
    )
    return ok(result, ctx, "locations")
