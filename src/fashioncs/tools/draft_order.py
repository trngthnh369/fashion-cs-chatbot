"""``create_draft_order``: a draft for staff, re-validated at the commit point.

Order of checks, all inside one transaction holding the conversation row lock:

1. the conversation belongs to the verified caller;
2. the idempotency key matches the content (it is derived, never a turn id);
3. an existing draft with that key is returned as is (a retried job, even one
   that runs after a newer message or a stock change, creates nothing new);
4. commit point: the inbound high-water mark and the draft version the turn read
   are still current, otherwise ``CONFLICT`` and nothing is written;
5. every line is re-validated (SKU, active style, stock at the fulfilling
   location, final price) and the shipping quote recomputed; any difference from
   what the customer confirmed is ``CONFLICT`` with per-field details.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Self

from pydantic import Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db import catalog as repo
from fashioncs.db.customers import customer_id_by_phone
from fashioncs.db.models import DraftOrder
from fashioncs.db.operations import draft_by_key, inbound_high_water_mark
from fashioncs.domain.promotions import Promotion, resolve_price
from fashioncs.domain.shipping import Method, ShippingQuote, quote
from fashioncs.tools.authz import caller_customer, owned_conversation
from fashioncs.tools.base import (
    ErrorCode,
    ErrorDetail,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ok,
    tool,
)
from fashioncs.tools.fields import Code, VnMobile
from fashioncs.tools.shipping import free_threshold, resolve_city

WAREHOUSE_KIND = "warehouse"
STORE_KIND = "store"
PENDING = "pending_staff_confirm"
DRAFT_PREFIX = "DR-"
DRAFT_ID_CHARS = 12
MAX_LINES = 10
MAX_LINE_QTY = 10
KEY_PATTERN = r"^[0-9a-f]{64}$"


class DraftLine(Schema):
    sku: Code
    qty: int = Field(ge=1, le=MAX_LINE_QTY)
    confirmed_unit_price: int = Field(ge=0)


class DraftCustomer(Schema):
    name: str = Field(min_length=1, max_length=80)
    phone: VnMobile
    street: str = Field(min_length=1, max_length=120)
    ward: str = Field(min_length=1, max_length=64)
    city: str = Field(min_length=1, max_length=64)


class DraftOrderInput(Schema):
    """The draft the customer confirmed, with the quote they saw."""

    version: int = Field(ge=0)
    lines: tuple[DraftLine, ...] = Field(min_length=1, max_length=MAX_LINES)
    customer: DraftCustomer
    method: Method
    pickup_store: Code | None = None
    note: str | None = Field(default=None, max_length=280)
    confirmed_shipping_fee: int = Field(ge=0)
    confirmed_total: int = Field(ge=0)
    idempotency_key: str = Field(pattern=KEY_PATTERN)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        skus = [line.sku for line in self.lines]
        if len(set(skus)) != len(skus):
            raise ValueError("each SKU appears once")
        if (self.method is Method.STORE_PICKUP) != (self.pickup_store is not None):
            raise ValueError("pickup_store is required for store pickup only")
        return self


class DraftLineResult(Schema):
    sku: str
    qty: int
    unit_price: int  # list price
    final_price: int  # per unit, after promotions


class DraftShipping(Schema):
    method: Method
    fee: int
    rule_id: str
    free_shipping_applied: bool


class DraftResult(Schema):
    draft_id: str
    lines: tuple[DraftLineResult, ...]
    shipping: DraftShipping
    total: int
    status: Literal["pending_staff_confirm"]


def draft_idempotency_key(conversation_id: str, inp: DraftOrderInput) -> str:
    """Content-derived key: the same confirmed content always yields the same key."""
    content = {
        "conversation_id": conversation_id,
        "lines": sorted((line.sku, line.qty) for line in inp.lines),
        "customer": inp.customer.model_dump(),
        "method": inp.method.value,
        "pickup_store": inp.pickup_store,
    }
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _stored_result(draft: DraftOrder) -> DraftResult:
    return DraftResult.model_validate(draft.payload["result"])


def _replay(draft: DraftOrder, inp: DraftOrderInput) -> DraftResult:
    """The stored draft, if the customer confirmed the same quote it holds.

    The key covers the content but not the prices: re-confirming the same lines at a
    new price must not silently return the old draft to staff.
    """
    stored = _stored_result(draft)
    confirmed = {line.sku: line.confirmed_unit_price for line in inp.lines}
    issues = [
        ErrorDetail(
            field="lines",
            issue="price_changed",
            expected=str(confirmed[line.sku]),
            actual=str(line.final_price),
        )
        for line in stored.lines
        if confirmed.get(line.sku) != line.final_price
    ]
    if (
        stored.shipping.fee != inp.confirmed_shipping_fee
        or stored.total != inp.confirmed_total
    ):
        issues.append(ErrorDetail(field="confirmed_total", issue="quote_changed"))
    if issues:
        raise ToolError(
            ErrorCode.CONFLICT,
            "a draft with other prices exists for this content",
            details=issues,
        )
    return stored


@dataclass(frozen=True, slots=True)
class _Pricing:
    """What re-validating one line needs, loaded once per draft."""

    now: datetime
    tier: str | None
    promos: list[Promotion]
    stock: dict[str, int]


async def _pricing(
    session: AsyncSession, inp: DraftOrderInput, ctx: ToolContext, location: str
) -> _Pricing:
    customer = await caller_customer(session, ctx)
    rows = await repo.stock_rows(session, [x.sku for x in inp.lines], location)
    return _Pricing(
        now=ctx.now(),
        tier=customer.tier if customer is not None else None,
        promos=await repo.promotions(session),
        stock={s.sku: s.qty for s in rows},
    )


async def _check_line(
    session: AsyncSession, index: int, line: DraftLine, pricing: _Pricing
) -> tuple[DraftLineResult | None, list[ErrorDetail]]:
    """Re-validate one confirmed line; issues never carry a stock quantity."""
    field = f"lines[{index}]"
    variant = await repo.get_variant(session, line.sku)
    style = await repo.get_style(session, variant.style_code) if variant else None
    if variant is None or style is None:
        raise ToolError(ErrorCode.INVALID_INPUT, f"{field}: no such SKU")
    if not style.active:
        return None, [ErrorDetail(field=field, issue="discontinued")]
    issues: list[ErrorDetail] = []
    available = pricing.stock.get(line.sku, 0)
    if available < line.qty:
        issue = "out_of_stock" if available == 0 else "insufficient_stock"
        issues.append(ErrorDetail(field=field, issue=issue))
    window = repo.window_at(await repo.price_windows(session, line.sku), pricing.now)
    if window is None:
        return None, [*issues, ErrorDetail(field=field, issue="no_price")]
    resolution = resolve_price(
        window.list_price,
        pricing.promos,
        at=pricing.now,
        item=repo.item_of(variant, style),
        tier=pricing.tier,
        qty=line.qty,
    )
    if resolution.final_price != line.confirmed_unit_price:
        issues.append(
            ErrorDetail(
                field=field,
                issue="price_changed",
                expected=str(line.confirmed_unit_price),
                actual=str(resolution.final_price),
            )
        )
    priced = DraftLineResult(
        sku=line.sku,
        qty=line.qty,
        unit_price=resolution.list_price,
        final_price=resolution.final_price,
    )
    return priced, issues


async def _fulfilment(session: AsyncSession, inp: DraftOrderInput) -> tuple[str, str]:
    """``(location, city for the shipping rule)``: the online warehouse or a store."""
    if inp.method is not Method.STORE_PICKUP:
        warehouses = await repo.locations(session, WAREHOUSE_KIND)
        if not warehouses:
            raise ToolError(ErrorCode.UNAVAILABLE, "no online warehouse configured")
        return warehouses[0].location_code, inp.customer.city
    stores = {s.location_code: s for s in await repo.locations(session, STORE_KIND)}
    store = stores.get(inp.pickup_store or "")
    if store is None:
        raise ToolError(ErrorCode.INVALID_INPUT, "pickup_store: no such store")
    return store.location_code, store.city


async def _shipping(
    session: AsyncSession,
    inp: DraftOrderInput,
    ctx: ToolContext,
    city: str,
    subtotal: int,
) -> ShippingQuote:
    rules = await repo.shipping_rules(session)
    shipping = quote(
        rules,
        city=resolve_city(city, rules),
        method=inp.method,
        subtotal_vnd=subtotal,
        free_threshold_vnd=free_threshold(ctx.policy.snapshot),
    )
    if shipping is None:
        raise ToolError(ErrorCode.INVALID_INPUT, "method: not offered there")
    return shipping


async def _revalidate(
    session: AsyncSession, inp: DraftOrderInput, ctx: ToolContext, key: str
) -> tuple[DraftResult, str]:
    """Recompute the draft now; ``CONFLICT`` when anything moved since confirmation."""
    location, ship_city = await _fulfilment(session, inp)
    pricing = await _pricing(session, inp, ctx, location)
    lines: list[DraftLineResult] = []
    issues: list[ErrorDetail] = []
    for index, line in enumerate(inp.lines):
        priced, line_issues = await _check_line(session, index, line, pricing)
        issues += line_issues
        if priced is not None:
            lines.append(priced)
    subtotal = sum(line.final_price * line.qty for line in lines)
    shipping = await _shipping(session, inp, ctx, ship_city, subtotal)
    total = subtotal + shipping.fee_vnd
    issues += _quote_issues(inp, shipping.fee_vnd, total, has_line_issues=bool(issues))
    if issues:
        raise ToolError(
            ErrorCode.CONFLICT, "the draft changed since confirmation", details=issues
        )
    result = DraftResult(
        draft_id=DRAFT_PREFIX + key[:DRAFT_ID_CHARS].upper(),
        lines=tuple(lines),
        shipping=DraftShipping(
            method=inp.method,
            fee=shipping.fee_vnd,
            rule_id=shipping.rule.rule_id,
            free_shipping_applied=shipping.free_shipping_applied,
        ),
        total=total,
        status=PENDING,
    )
    return result, location


@tool(
    "create_draft_order",
    ToolKind.WRITE,
    DraftOrderInput,
    DraftResult,
    secret_fields=frozenset({"customer"}),
)
async def create_draft_order(inp: DraftOrderInput, ctx: ToolContext) -> Ok[DraftResult]:
    key = draft_idempotency_key(ctx.conversation_id, inp)
    if key != inp.idempotency_key:
        raise ToolError(ErrorCode.INVALID_INPUT, "idempotency key does not match")
    async with ctx.sessions.begin() as session:
        conversation = await owned_conversation(session, ctx)
        existing = await draft_by_key(session, key)
        if existing is not None:
            return ok(_replay(existing, inp), ctx, "draft_orders:replay")
        hwm = await inbound_high_water_mark(session, ctx.conversation_id)
        if hwm != ctx.inbound_hwm or conversation.draft_version != inp.version:
            raise ToolError(
                ErrorCode.CONFLICT,
                "the conversation moved on; recompute the draft",
                details=[ErrorDetail(field="conversation", issue="superseded")],
            )
        result, location = await _revalidate(session, inp, ctx, key)
        matched = await customer_id_by_phone(session, inp.customer.phone)
        session.add(
            DraftOrder(
                draft_id=result.draft_id,
                conversation_id=ctx.conversation_id,
                idempotency_key=key,
                payload=_payload(inp, result, ctx, location, matched),
                status=PENDING,
                created_at=ctx.now(),
            )
        )
    return ok(result, ctx, "draft_orders")


def _quote_issues(
    inp: DraftOrderInput, fee: int, total: int, *, has_line_issues: bool
) -> list[ErrorDetail]:
    issues: list[ErrorDetail] = []
    if fee != inp.confirmed_shipping_fee:
        issues.append(
            ErrorDetail(
                field="confirmed_shipping_fee",
                issue="shipping_changed",
                expected=str(inp.confirmed_shipping_fee),
                actual=str(fee),
            )
        )
    # A changed line already explains a changed total; report the total alone only
    # when nothing else moved (the confirmed total itself was wrong).
    if not has_line_issues and not issues and total != inp.confirmed_total:
        issues.append(
            ErrorDetail(
                field="confirmed_total",
                issue="total_mismatch",
                expected=str(inp.confirmed_total),
                actual=str(total),
            )
        )
    return issues


def _payload(
    inp: DraftOrderInput,
    result: DraftResult,
    ctx: ToolContext,
    location: str,
    phone_match: str | None,
) -> dict[str, Any]:
    """What staff need to confirm the order (full contact details stay in the DB).

    ``phone_match_unverified`` is a customer record with the typed phone: a hint
    for staff only, never proof of identity (anyone can type a phone number).
    """
    return {
        "phone_match_unverified": phone_match,
        "result": result.model_dump(mode="json"),
        "customer": inp.customer.model_dump(),
        "fulfilment_location": location,
        "note": inp.note,
        "version": inp.version,
        "snapshot_id": ctx.policy.snapshot_id,
        "build_id": ctx.build_id,
    }
