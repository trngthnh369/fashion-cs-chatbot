"""Write tools: draft orders (commit point, re-validation, idempotency) and handoff."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.data.dataset import Dataset
from fashioncs.db.models import Conversation, DraftOrder, HandoffTicket, Stock
from fashioncs.domain.shipping import Method
from fashioncs.tools import REGISTRY
from fashioncs.tools.base import Err, ErrorCode, Ok, ToolContext, ToolResult
from fashioncs.tools.draft_order import (
    DraftCustomer,
    DraftLine,
    DraftOrderInput,
    create_draft_order,
    draft_idempotency_key,
)
from fashioncs.tools.handoff import (
    HandoffInput,
    HandoffReason,
    Priority,
    handoff_to_staff,
)
from fashioncs.tools.price import GetPriceInput, get_price
from fashioncs.tools.shipping import ShippingQuoteInput, get_shipping_quote
from tool_support import ContextFactory, add_conversation

pytestmark = pytest.mark.integration

STRANGER = "1111111111111111"
BUYER = DraftCustomer(
    name="Nguyễn Thị Lan",
    phone="0100123456",
    street="Số 5 Đường Lá Mai",
    ward="Phường Hoàn Kiếm",
    city="Hà Nội",
)


def _ok[T: Any](result: ToolResult[T]) -> T:
    assert isinstance(result, Ok), result
    return result.data


def _err(result: ToolResult[Any]) -> Err:
    assert isinstance(result, Err), result
    return result


def _stocked_sku(
    dataset: Dataset, location: str = "ONLINE_WH", min_qty: int = 3
) -> str:
    active = {s["style_code"] for s in dataset.tables["styles"] if s["active"]}
    variants = {v["sku"]: v["style_code"] for v in dataset.tables["variants"]}
    return next(
        s["sku"]
        for s in dataset.tables["stock"]
        if s["location_code"] == location
        and s["qty"] >= min_qty
        and variants[s["sku"]] in active
    )


async def _confirmed_draft(
    ctx: ToolContext,
    skus: list[str],
    *,
    method: Method = Method.STANDARD,
    pickup_store: str | None = None,
    version: int = 0,
) -> DraftOrderInput:
    """Build the draft the way the engine does: prices and quote from the tools."""
    lines = []
    for sku in skus:
        price = _ok(await get_price(GetPriceInput(sku=sku), ctx))
        lines.append(DraftLine(sku=sku, qty=1, confirmed_unit_price=price.final_price))
    subtotal = sum(line.confirmed_unit_price for line in lines)
    quote = _ok(
        await get_shipping_quote(
            ShippingQuoteInput(
                city="Hà Nội" if pickup_store == "HN01" or not pickup_store else "x",
                method=method,
                subtotal=subtotal,
            ),
            ctx,
        )
    )
    draft = DraftOrderInput(
        version=version,
        lines=tuple(lines),
        customer=BUYER,
        method=method,
        pickup_store=pickup_store,
        confirmed_shipping_fee=quote.fee,
        confirmed_total=subtotal + quote.fee,
        idempotency_key="0" * 64,
    )
    key = draft_idempotency_key(ctx.conversation_id, draft)
    return draft.model_copy(update={"idempotency_key": key})


async def _count(engine: AsyncEngine, column: Any) -> int:
    async with engine.connect() as conn:
        return int(await conn.scalar(select(func.count(column))) or 0)


async def _set_stock(engine: AsyncEngine, sku: str, location: str, qty: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            update(Stock)
            .where(Stock.sku == sku, Stock.location_code == location)
            .values(qty=qty)
        )


# --- create_draft_order -------------------------------------------------------------


async def test_a_confirmed_draft_is_written_once(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx(inbound_hwm=2)
    await add_conversation(seeded_engine, ctx, customer_turns=2)
    draft = await _confirmed_draft(ctx, [_stocked_sku(dataset)])

    first = _ok(await create_draft_order(draft, ctx))
    retried = _ok(await create_draft_order(draft, ctx))

    assert first == retried
    assert first.status == "pending_staff_confirm"
    assert first.total == draft.confirmed_total
    assert await _count(seeded_engine, DraftOrder.draft_id) == 1


async def test_stock_dropping_to_zero_is_a_conflict(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    sku = _stocked_sku(dataset)
    original = next(
        s["qty"]
        for s in dataset.tables["stock"]
        if s["sku"] == sku and s["location_code"] == "ONLINE_WH"
    )
    draft = await _confirmed_draft(ctx, [sku])
    try:
        await _set_stock(seeded_engine, sku, "ONLINE_WH", 0)
        result = await create_draft_order(draft, ctx)
    finally:
        await _set_stock(seeded_engine, sku, "ONLINE_WH", original)

    err = _err(result)
    assert err.code is ErrorCode.CONFLICT
    assert [(d.field, d.issue) for d in err.details] == [("lines[0]", "out_of_stock")]
    assert await _count(seeded_engine, DraftOrder.draft_id) == 0


async def test_a_retry_after_the_stock_drop_still_returns_the_draft(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    sku = _stocked_sku(dataset)
    draft = await _confirmed_draft(ctx, [sku])
    first = _ok(await create_draft_order(draft, ctx))
    original = next(
        s["qty"]
        for s in dataset.tables["stock"]
        if s["sku"] == sku and s["location_code"] == "ONLINE_WH"
    )
    try:
        await _set_stock(seeded_engine, sku, "ONLINE_WH", 0)
        retried = _ok(await create_draft_order(draft, make_ctx(inbound_hwm=5)))
    finally:
        await _set_stock(seeded_engine, sku, "ONLINE_WH", original)

    assert retried == first


async def test_a_replay_with_other_confirmed_prices_is_a_conflict(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    draft = await _confirmed_draft(ctx, [_stocked_sku(dataset)])
    _ok(await create_draft_order(draft, ctx))
    line = draft.lines[0]
    repriced = draft.model_copy(
        update={
            "lines": (
                line.model_copy(
                    update={"confirmed_unit_price": line.confirmed_unit_price + 1000}
                ),
            ),
            "confirmed_total": draft.confirmed_total + 1000,
        }
    )

    err = _err(await create_draft_order(repriced, ctx))

    assert err.code is ErrorCode.CONFLICT
    assert {d.issue for d in err.details} == {"price_changed", "quote_changed"}
    assert await _count(seeded_engine, DraftOrder.draft_id) == 1


async def test_a_changed_price_or_fee_is_a_conflict(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    draft = await _confirmed_draft(ctx, [_stocked_sku(dataset)])
    line = draft.lines[0]
    stale = draft.model_copy(
        update={
            "lines": (
                line.model_copy(
                    update={"confirmed_unit_price": line.confirmed_unit_price + 1000}
                ),
            ),
            "confirmed_shipping_fee": draft.confirmed_shipping_fee + 1000,
        }
    )

    err = _err(await create_draft_order(stale, ctx))

    assert err.code is ErrorCode.CONFLICT
    assert {d.issue for d in err.details} == {"price_changed", "shipping_changed"}


async def test_a_wrong_total_alone_is_a_conflict(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    draft = await _confirmed_draft(ctx, [_stocked_sku(dataset)])

    err = _err(
        await create_draft_order(
            draft.model_copy(update={"confirmed_total": draft.confirmed_total + 1}), ctx
        )
    )

    assert [d.issue for d in err.details] == ["total_mismatch"]


async def test_a_newer_message_or_draft_version_blocks_the_write(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx(inbound_hwm=1)
    await add_conversation(seeded_engine, ctx, customer_turns=2, draft_version=3)
    sku = _stocked_sku(dataset)

    newer_message = await create_draft_order(
        await _confirmed_draft(ctx, [sku], version=3), ctx
    )
    current = make_ctx(inbound_hwm=2)
    stale_version = await create_draft_order(
        await _confirmed_draft(current, [sku], version=2), current
    )
    ok_now = await create_draft_order(
        await _confirmed_draft(current, [sku], version=3), current
    )

    assert _err(newer_message).code is ErrorCode.CONFLICT
    assert _err(stale_version).code is ErrorCode.CONFLICT
    assert isinstance(ok_now, Ok)


async def test_the_idempotency_key_must_match_the_content(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    draft = await _confirmed_draft(ctx, [_stocked_sku(dataset)])

    err = _err(
        await create_draft_order(
            draft.model_copy(update={"idempotency_key": "a" * 64}), ctx
        )
    )

    assert err.code is ErrorCode.INVALID_INPUT


async def test_store_pickup_checks_the_store_stock(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    sku = _stocked_sku(dataset, location="HN01", min_qty=1)

    draft = await _confirmed_draft(
        ctx, [sku], method=Method.STORE_PICKUP, pickup_store="HN01"
    )
    data = _ok(await create_draft_order(draft, ctx))

    assert data.shipping.fee == 0
    assert data.shipping.rule_id == "SHR-HN-PICK"


async def test_draft_input_errors(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    draft = await _confirmed_draft(ctx, [_stocked_sku(dataset)])
    unknown = draft.model_copy(
        update={"lines": (DraftLine(sku="NOPE-1", qty=1, confirmed_unit_price=1),)}
    )
    unknown = unknown.model_copy(
        update={"idempotency_key": draft_idempotency_key(ctx.conversation_id, unknown)}
    )
    raw = draft.model_dump(mode="json") | {"pickup_store": "HN01"}

    assert _err(await create_draft_order(unknown, ctx)).code is ErrorCode.INVALID_INPUT
    assert _err(await REGISTRY["create_draft_order"].call_raw(raw, ctx)).code is (
        ErrorCode.INVALID_INPUT
    )


async def test_drafts_only_in_the_callers_own_conversation(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    await add_conversation(seeded_engine, make_ctx(psid=STRANGER))
    intruder = make_ctx()
    draft = await _confirmed_draft(intruder, [_stocked_sku(dataset)])

    assert _err(await create_draft_order(draft, intruder)).code is ErrorCode.FORBIDDEN


# --- handoff_to_staff ---------------------------------------------------------------


def _handoff(**overrides: Any) -> HandoffInput:
    values: dict[str, Any] = {
        "reason_code": HandoffReason.CUSTOMER_REQUEST,
        "priority": Priority.NORMAL,
        "summary": "Khách muốn gặp nhân viên",
        "transcript_ref": "conv-1#t2",
    }
    return HandoffInput(**(values | overrides))


async def test_handoff_opens_one_ticket_and_sets_takeover(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)

    first = _ok(await handoff_to_staff(_handoff(), ctx))
    again = _ok(await handoff_to_staff(_handoff(), make_ctx(inbound_hwm=9)))

    assert first == again
    assert await _count(seeded_engine, HandoffTicket.ticket_id) == 1
    async with seeded_engine.connect() as conn:
        takeover = await conn.scalar(select(Conversation.takeover))
    assert takeover is True


async def test_handoff_with_a_draft_of_this_conversation(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)
    draft = _ok(
        await create_draft_order(
            await _confirmed_draft(ctx, [_stocked_sku(dataset)]), ctx
        )
    )

    ticket = await handoff_to_staff(
        _handoff(reason_code=HandoffReason.DRAFT_ORDER, draft_id=draft.draft_id), ctx
    )
    foreign = await handoff_to_staff(_handoff(draft_id="DR-000000000000"), ctx)

    assert isinstance(ticket, Ok)
    assert _err(foreign).code is ErrorCode.INVALID_INPUT


async def test_handoff_only_in_the_callers_own_conversation(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    await add_conversation(seeded_engine, make_ctx(psid=STRANGER))

    result = await handoff_to_staff(_handoff(), make_ctx())

    assert _err(result).code is ErrorCode.FORBIDDEN
