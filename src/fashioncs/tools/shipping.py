"""``get_shipping_quote``: fee and lead time for a city, method and subtotal.

Addresses are ward + city (Vietnam's two-tier administration); the ward is part of
the address but no fee depends on it. The free-shipping threshold is read from the
policy snapshot of the call, never from a constant.
"""

from __future__ import annotations

from pydantic import Field

from fashioncs.db import catalog as repo
from fashioncs.domain.geo import canonical_city
from fashioncs.domain.shipping import ANY_CITY, Method, ShippingRule, quote
from fashioncs.knowledge.snapshot import PolicySnapshot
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

MAX_SUBTOTAL = 1_000_000_000
THRESHOLD_PARAM = "free_shipping_threshold_vnd"


class ShippingQuoteInput(Schema):
    city: str = Field(min_length=1, max_length=64)
    ward: str | None = Field(default=None, max_length=64)
    method: Method
    subtotal: int = Field(ge=0, le=MAX_SUBTOTAL)


class LeadTime(Schema):
    min: int
    max: int


class ShippingQuoteInfo(Schema):
    fee: int
    free_shipping_applied: bool
    free_shipping_threshold: int
    lead_time_days: LeadTime
    rule_id: str
    rule_city: str  # the matched city, or "*" for the nationwide rule
    snapshot_id: str


def free_threshold(snapshot: PolicySnapshot) -> int:
    """The snapshot's free-shipping threshold; a broken policy is ``UNAVAILABLE``."""
    try:
        value = snapshot.params("shipping")[THRESHOLD_PARAM]
    except LookupError as exc:  # KeyError included: no revision or no param
        raise ToolError(ErrorCode.UNAVAILABLE, "shipping policy unavailable") from exc
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(ErrorCode.UNAVAILABLE, "shipping policy unavailable")
    return value


def resolve_city(text: str, rules: list[ShippingRule]) -> str:
    """The rule city ``text`` names; unknown cities use the nationwide rule."""
    known = {r.city for r in rules if r.city != ANY_CITY}
    return canonical_city(text, known) or text.strip()


@tool("get_shipping_quote", ToolKind.READ, ShippingQuoteInput, ShippingQuoteInfo)
async def get_shipping_quote(
    inp: ShippingQuoteInput, ctx: ToolContext
) -> Ok[ShippingQuoteInfo]:
    async with ctx.sessions() as session:
        rules = await repo.shipping_rules(session)
    snapshot = ctx.policy.snapshot
    threshold = free_threshold(snapshot)
    result = quote(
        rules,
        city=resolve_city(inp.city, rules),
        method=inp.method,
        subtotal_vnd=inp.subtotal,
        free_threshold_vnd=threshold,
    )
    if result is None:
        raise ToolError(ErrorCode.NOT_FOUND, f"{inp.method} is not offered there")
    info = ShippingQuoteInfo(
        fee=result.fee_vnd,
        free_shipping_applied=result.free_shipping_applied,
        free_shipping_threshold=threshold,
        lead_time_days=LeadTime(
            min=result.rule.lead_min_days, max=result.rule.lead_max_days
        ),
        rule_id=result.rule.rule_id,
        rule_city=result.rule.city,
        snapshot_id=snapshot.snapshot_id,
    )
    return ok(info, ctx, f"shipping_rules+policy:{snapshot.snapshot_id}")
