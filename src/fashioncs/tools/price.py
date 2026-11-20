"""``get_price``: the final unit price of a SKU from the deterministic promotion engine.

Tier discounts apply only to a customer resolved from the verified caller. A bundle
promotion counts units of one order line (``qty``): two different styles do not
combine into a bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import AwareDatetime, Field

from fashioncs.db import catalog as repo
from fashioncs.db.models import Price
from fashioncs.domain.promotions import Item, PriceResolution, Promotion, resolve_price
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
from fashioncs.tools.fields import Code

MAX_QTY = 20


class GetPriceInput(Schema):
    sku: Code
    at: AwareDatetime | None = None
    qty: int = Field(default=1, ge=1, le=MAX_QTY)


class AppliedPromo(Schema):
    promo_id: str
    label: str
    discount: int


class PriceInfo(Schema):
    sku: str
    list_price: int
    promotions: tuple[AppliedPromo, ...]
    final_price: int
    valid_until: datetime | None
    tier_applied: str | None


@dataclass(frozen=True, slots=True)
class PriceInputs:
    """Everything one price was resolved from."""

    at: datetime
    windows: list[Price]
    promos: list[Promotion]
    item: Item
    tier: str | None


def valid_until(inputs: PriceInputs, resolution: PriceResolution) -> datetime | None:
    """The first instant after ``at`` at which this price can change."""
    at = inputs.at
    applied = {a.promo_id for a in resolution.applied}
    ends = [w.valid_from for w in inputs.windows if w.valid_from > at]
    ends += [w.valid_to for w in inputs.windows if w.valid_to and w.valid_to > at]
    for promo in inputs.promos:
        if promo.promo_id in applied and promo.valid_to is not None:
            ends.append(promo.valid_to)
        tier_ok = promo.customer_tier in (None, inputs.tier)
        if promo.valid_from > at and tier_ok and promo.covers(inputs.item):
            ends.append(promo.valid_from)
    return min(ends, default=None)


@tool("get_price", ToolKind.READ, GetPriceInput, PriceInfo)
async def get_price(inp: GetPriceInput, ctx: ToolContext) -> Ok[PriceInfo]:
    at = inp.at or ctx.now()
    async with ctx.sessions() as session:
        variant = await repo.get_variant(session, inp.sku)
        style = await repo.get_style(session, variant.style_code) if variant else None
        if variant is None or style is None:
            raise ToolError(ErrorCode.NOT_FOUND, "no such SKU")
        customer = await caller_customer(session, ctx)
        inputs = PriceInputs(
            at=at,
            windows=await repo.price_windows(session, inp.sku),
            promos=await repo.promotions(session),
            item=repo.item_of(variant, style),
            tier=customer.tier if customer is not None else None,
        )
    window = repo.window_at(inputs.windows, at)
    if window is None:
        raise ToolError(ErrorCode.NOT_FOUND, "no list price in force at that time")
    resolution = resolve_price(
        window.list_price,
        inputs.promos,
        at=at,
        item=inputs.item,
        tier=inputs.tier,
        qty=inp.qty,
    )
    applied = {a.promo_id for a in resolution.applied}
    tier_promo = any(p.promo_id in applied and p.customer_tier for p in inputs.promos)
    info = PriceInfo(
        sku=inp.sku,
        list_price=resolution.list_price,
        promotions=tuple(
            AppliedPromo(promo_id=a.promo_id, label=a.label, discount=a.discount)
            for a in resolution.applied
        ),
        final_price=resolution.final_price,
        valid_until=valid_until(inputs, resolution),
        tier_applied=inputs.tier if tier_promo else None,
    )
    return ok(info, ctx, "prices+promotions")
