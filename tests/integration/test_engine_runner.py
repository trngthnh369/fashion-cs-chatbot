"""The turn runner on the seeded world: durable state, commit points, crashes.

Keyless (``FakeLLM`` scripts the understanding); the real write tools run their
commit-point checks against ``fashioncs_test``. A "crash" is an exception raised
by a wrapped write gateway, before or after the real tool call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.db.engine import create_session_factory
from fashioncs.db.models import Conversation, DraftOrder, HandoffTicket, Turn
from fashioncs.engine.gateway import (
    RegistryTools,
    RegistryWrites,
    ToolGateway,
    WriteGateway,
)
from fashioncs.engine.run_types import DRAFT_TTL
from fashioncs.engine.runner import Inbound, StateConflict, TurnRunner
from fashioncs.engine.state import decode
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.fake import FakeLLM
from fashioncs.tools.base import (
    Err,
    ErrorCode,
    Ok,
    ToolContext,
    ToolResult,
    VerifiedCaller,
)
from fashioncs.tools.draft_order import DraftOrderInput, DraftResult
from fashioncs.tools.handoff import HandoffInput, HandoffResult
from fashioncs.tools.returns import ReturnRequestInput, ReturnRequestResult
from fashioncs.tools.stock import CheckStockInput, StockStatus, check_stock
from tool_support import FIXTURE_PSID, WORLD_NOW, ContextFactory

pytestmark = pytest.mark.integration

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[2] / "knowledge" / "teencode.yaml"
)
CALLER = VerifiedCaller("messenger", "page-1", FIXTURE_PSID)
STRANGER = VerifiedCaller("messenger", "page-1", "1111111111111111")
CONTACT = (
    "mình tên Lan, sđt 0912345678, địa chỉ 12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh"
)


class Crash(RuntimeError):
    """Stands for the process dying at that point."""


def _said(
    *intents: tuple[Intent, float], language: str = "vi", **entities: object
) -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=n, confidence=c) for n, c in intents],
        entities=EntitiesOutput(**entities),  # type: ignore[arg-type]
        normalized_query=None,
        language=language,  # type: ignore[arg-type]
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
    )


@dataclass
class CrashingWrites:
    """The real writes, dying before or after the draft is written."""

    inner: WriteGateway
    when: str  # "before" | "after"

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        if self.when == "before":
            raise Crash("before the write")
        await self.inner.create_draft_order(inp)
        raise Crash("after the write, before the result is saved")

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        return await self.inner.handoff_to_staff(inp)


def _runner(
    make_ctx: ContextFactory,
    engine: AsyncEngine,
    *script: UnderstandingOutput,
    crash: str | None = None,
    caller: VerifiedCaller = CALLER,
) -> tuple[TurnRunner, FakeLLM]:
    llm = FakeLLM(script=list(script))

    def contexts(
        conversation_id: str, inbound_hwm: int, given: VerifiedCaller
    ) -> ToolContext:
        return make_ctx(
            psid=given.channel_user_id,
            conversation_id=conversation_id,
            inbound_hwm=inbound_hwm,
        )

    writes: Callable[[ToolContext], WriteGateway] = RegistryWrites
    if crash is not None:
        when = crash

        def writes(ctx: ToolContext) -> WriteGateway:
            return CrashingWrites(RegistryWrites(ctx), when)

    runner = TurnRunner(
        llm=llm,
        teencode=TEENCODE,
        sessions=create_session_factory(engine),
        contexts=contexts,
        clock=lambda: WORLD_NOW,
        writes=writes,
    )
    return runner, llm


async def _in_stock_sizes(make_ctx: ContextFactory) -> list[str]:
    ctx = make_ctx()
    sizes = []
    for size in ("M", "L", "S", "XL"):
        stock = await check_stock(CheckStockInput(sku=f"OT007-BLK-{size}"), ctx)
        if isinstance(stock, Ok) and stock.data.online_status is not StockStatus.OUT:
            sizes.append(size)
    return sizes


async def _in_stock_size(make_ctx: ContextFactory) -> str:
    sizes = await _in_stock_sizes(make_ctx)
    if not sizes:
        pytest.skip("no OT007 black size in stock online in the seeded world")
    return sizes[0]


def _order_script(size: str, *last: UnderstandingOutput) -> list[UnderstandingOutput]:
    return [
        _said((Intent.ORDER_CAPTURE, 0.9), size=size),
        _said(
            (Intent.ORDER_CAPTURE, 0.9),
            name="Lan",
            phone="0912345678",
            address="12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh",
        ),
        *last,
    ]


async def _count(engine: AsyncEngine, model: Any) -> int:
    async with engine.connect() as conn:
        return int(await conn.scalar(select(func.count()).select_from(model)) or 0)


async def _state(engine: AsyncEngine) -> Any:
    async with engine.connect() as conn:
        raw = await conn.scalar(select(Conversation.state))
    return decode(raw)


async def _two_turns(runner: TurnRunner, size: str) -> None:
    await runner.handle(Inbound(CALLER, "m1", f"đặt áo khoác chần bông size {size}"))
    shown = await runner.handle(Inbound(CALLER, "m2", CONTACT))
    assert shown.reply is not None
    assert 'trả lời "ok"' in shown.reply


async def test_an_order_over_three_turns_ends_in_one_draft_and_one_ticket(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    runner, _ = _runner(
        make_ctx, seeded_engine, *_order_script(size, _said((Intent.OTHER, 0.3)))
    )
    await _two_turns(runner, size)

    done = await runner.handle(Inbound(CALLER, "m3", "ok shop"))
    again = await runner.handle(Inbound(CALLER, "m3", "ok shop"))  # redelivered

    assert done.kind == "replied"
    assert done.reply is not None
    assert "đã gửi đơn nháp DR-" in done.reply
    assert again.kind == "duplicate"
    assert await _count(seeded_engine, DraftOrder) == 1
    assert await _count(seeded_engine, HandoffTicket) == 1
    state = await _state(seeded_engine)
    assert (state.commit, state.order) == (None, None)
    async with seeded_engine.connect() as conn:
        customer_turns = await conn.scalar(
            select(func.count()).where(Turn.role == "customer")
        )
    assert customer_turns == 3  # the redelivery inserted nothing


async def test_after_the_handoff_the_bot_stays_silent(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    runner, llm = _runner(
        make_ctx, seeded_engine, *_order_script(size, _said((Intent.OTHER, 0.3)))
    )
    await _two_turns(runner, size)
    await runner.handle(Inbound(CALLER, "m3", "ok shop"))
    calls = len(llm.calls)

    silent = await runner.handle(Inbound(CALLER, "m4", "shop ơi còn đó không"))

    assert silent.kind == "takeover"
    assert len(llm.calls) == calls  # no model call while staff have it


@pytest.mark.parametrize("when", ["before", "after"])
async def test_a_crash_at_the_commit_point_resumes_to_exactly_one_draft(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, when: str
) -> None:
    size = await _in_stock_size(make_ctx)
    crashing, _ = _runner(
        make_ctx,
        seeded_engine,
        *_order_script(size, _said((Intent.OTHER, 0.3))),
        crash=when,
    )
    await _two_turns(crashing, size)
    with pytest.raises(Crash):
        await crashing.handle(Inbound(CALLER, "m3", "ok shop"))
    assert (await _state(seeded_engine)).commit is not None  # the intent survived

    # The job retries the same message on a fresh process: no model call needed.
    retried, llm = _runner(make_ctx, seeded_engine)
    resumed = await retried.handle(Inbound(CALLER, "m3", "ok shop"))

    assert resumed.reply is not None
    assert "đã gửi đơn nháp DR-" in resumed.reply
    assert llm.calls == []
    assert await _count(seeded_engine, DraftOrder) == 1
    assert await _count(seeded_engine, HandoffTicket) == 1
    assert (await _state(seeded_engine)).commit is None


async def test_a_newer_message_after_a_crash_aborts_the_write_and_reconfirms(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    crashing, _ = _runner(
        make_ctx,
        seeded_engine,
        *_order_script(size, _said((Intent.OTHER, 0.3))),
        crash="before",
    )
    await _two_turns(crashing, size)
    with pytest.raises(Crash):
        await crashing.handle(Inbound(CALLER, "m3", "ok shop"))

    later, _ = _runner(make_ctx, seeded_engine, _said((Intent.OTHER, 0.3)))
    reply = await later.handle(Inbound(CALLER, "m4", "à khoan, cho mình xem lại"))

    assert await _count(seeded_engine, DraftOrder) == 0  # never written
    assert reply.reply is not None
    assert "xác nhận lần nữa" in reply.reply
    state = await _state(seeded_engine)
    assert state.commit is None
    assert state.order is not None
    assert state.order.aborts == 1


async def test_a_stranger_asking_to_return_an_order_learns_nothing(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    runner, _ = _runner(
        make_ctx,
        seeded_engine,
        _said((Intent.RETURN_EXCHANGE, 0.9), order_id="LS-90003"),
        caller=STRANGER,
    )

    outcome = await runner.handle(Inbound(STRANGER, "s1", "mình muốn trả đơn LS-90003"))

    assert outcome.reply is not None
    assert "tài khoản đã đặt đơn" in outcome.reply


@dataclass
class FailingWrites:
    """The draft write keeps timing out; the handoff is real."""

    inner: WriteGateway

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        return Err(code=ErrorCode.TIMEOUT, retryable=True, message="slow")

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        return await self.inner.handoff_to_staff(inp)


async def test_a_write_that_keeps_failing_is_retried_then_handed_to_staff(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    runner, _ = _runner(
        make_ctx, seeded_engine, *_order_script(size, _said((Intent.OTHER, 0.3)))
    )
    runner.writes = lambda ctx: FailingWrites(RegistryWrites(ctx))
    await _two_turns(runner, size)

    first = await runner.handle(Inbound(CALLER, "m3", "ok shop"))
    second = await runner.handle(Inbound(CALLER, "m3", "ok shop"))  # job retry
    third = await runner.handle(Inbound(CALLER, "m3", "ok shop"))
    fourth = await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    assert [first.kind, second.kind] == ["unavailable", "unavailable"]
    assert third.reply is not None
    assert "chuyển cho nhân viên" in third.reply
    assert fourth.kind == "duplicate"
    assert await _count(seeded_engine, DraftOrder) == 0
    assert await _count(seeded_engine, HandoffTicket) == 1
    assert (await _state(seeded_engine)).commit is None


@dataclass
class CrashAfterHandoff:
    inner: WriteGateway

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        return await self.inner.create_draft_order(inp)

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        await self.inner.handoff_to_staff(inp)
        raise Crash("after the handoff, before the final save")


async def test_a_crash_after_the_handoff_still_acknowledges_the_draft(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    runner, _ = _runner(
        make_ctx, seeded_engine, *_order_script(size, _said((Intent.OTHER, 0.3)))
    )
    runner.writes = lambda ctx: CrashAfterHandoff(RegistryWrites(ctx))
    await _two_turns(runner, size)
    with pytest.raises(Crash):
        await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    retried, _ = _runner(make_ctx, seeded_engine)
    resumed = await retried.handle(Inbound(CALLER, "m3", "ok shop"))

    assert resumed.reply is not None
    assert "đã gửi đơn nháp DR-" in resumed.reply  # takeover did not swallow it
    assert await _count(seeded_engine, DraftOrder) == 1
    assert await _count(seeded_engine, HandoffTicket) == 1
    assert (await _state(seeded_engine)).commit is None


# --- review follow-ups: changes, races, expiry, language, abort cap ------------------


async def test_a_size_change_on_the_confirm_stays_on_the_drafts_product(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    sizes = await _in_stock_sizes(make_ctx)
    if len(sizes) < 2:
        pytest.skip("needs two OT007 black sizes in stock online")
    size, other = sizes[:2]
    runner, _ = _runner(
        make_ctx,
        seeded_engine,
        *_order_script(
            size, _said((Intent.OTHER, 0.3), size=other), _said((Intent.OTHER, 0.3))
        ),
    )
    await _two_turns(runner, size)

    changed = await runner.handle(Inbound(CALLER, "m3", f"ok nhưng đổi size {other}"))
    done = await runner.handle(Inbound(CALLER, "m4", "ok shop"))

    # Re-shown for the new size, not a product search on the change message.
    assert changed.reply is not None
    assert 'trả lời "ok"' in changed.reply
    assert f"size {other}" in changed.reply
    assert done.reply is not None
    assert "đã gửi đơn nháp DR-" in done.reply
    async with seeded_engine.connect() as conn:
        payload = await conn.scalar(select(DraftOrder.payload))
    skus = [x["sku"] for x in payload["result"]["lines"]]
    assert skus == [f"OT007-BLK-{other}"]


@dataclass
class Racing:
    """Read tools that let another writer save the state first, once."""

    inner: ToolGateway
    engine: AsyncEngine
    raced: list[bool] = field(default_factory=list)

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.inner, name)

        async def call(*args: Any, **kwargs: Any) -> Any:
            if not self.raced:
                self.raced.append(True)
                async with self.engine.begin() as conn:
                    await conn.execute(
                        update(Conversation).values(
                            state_version=Conversation.state_version + 1
                        )
                    )
            return await method(*args, **kwargs)

        return call


async def test_a_concurrent_save_raises_and_the_retry_answers_once(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    first = _said((Intent.ORDER_CAPTURE, 0.9), size=size)
    runner, _ = _runner(make_ctx, seeded_engine, first, first)
    raced: list[bool] = []
    runner.reads = lambda ctx: Racing(RegistryTools(ctx), seeded_engine, raced)
    text = f"đặt áo khoác chần bông size {size}"

    with pytest.raises(StateConflict):
        await runner.handle(Inbound(CALLER, "m1", text))
    assert (await _state(seeded_engine)).handled_seq == 0  # nothing overwritten

    retried = await runner.handle(Inbound(CALLER, "m1", text))

    assert retried.kind == "replied"
    async with seeded_engine.connect() as conn:
        roles = (await conn.execute(select(Turn.role))).scalars().all()
    assert sorted(roles) == ["bot", "customer"]  # stored once, answered once


async def test_a_draft_left_past_its_ttl_is_dropped_before_the_yes(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    runner, _ = _runner(
        make_ctx,
        seeded_engine,
        *_order_script(size, _said((Intent.ORDER_CAPTURE, 0.9))),
    )
    await _two_turns(runner, size)
    runner.clock = lambda: WORLD_NOW + DRAFT_TTL + timedelta(minutes=1)

    late = await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    assert late.reply is not None
    assert "DR-" not in late.reply
    assert await _count(seeded_engine, DraftOrder) == 0
    state = await _state(seeded_engine)
    assert state.commit is None
    assert state.order is None or state.order.phone is None  # contact dropped


async def test_a_bare_ok_keeps_the_conversations_english(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    address = "12 Le Loi, Phuong Ben Thanh, Ho Chi Minh"
    runner, _ = _runner(
        make_ctx,
        seeded_engine,
        _said((Intent.ORDER_CAPTURE, 0.9), size=size),
        _said(
            (Intent.ORDER_CAPTURE, 0.9),
            language="en",
            name="Lan",
            phone="0912345678",
            address=address,
        ),
        _said((Intent.OTHER, 0.3), language="vi"),
    )
    await runner.handle(Inbound(CALLER, "m1", f"đặt áo khoác chần bông size {size}"))
    shown = await runner.handle(
        Inbound(CALLER, "m2", f"my name is Lan, phone 0912345678, address {address}")
    )
    assert shown.reply is not None
    assert "Lan" in shown.reply

    # "ạ" makes code read the message as Vietnamese; a bare yes keeps English.
    done = await runner.handle(Inbound(CALLER, "m3", "ok ạ"))

    assert done.reply is not None
    assert "We have sent draft order DR-" in done.reply


async def test_more_aborted_writes_than_the_cap_go_to_staff(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    first, _ = _runner(
        make_ctx,
        seeded_engine,
        *_order_script(size, _said((Intent.OTHER, 0.3))),
        crash="before",
    )
    await _two_turns(first, size)
    with pytest.raises(Crash):
        await first.handle(Inbound(CALLER, "m3", "ok shop"))
    seq = 3
    for _ in range(2):  # two aborts are shown again for a new yes
        later, _ = _runner(make_ctx, seeded_engine, _said((Intent.OTHER, 0.3)))
        seq += 1
        shown = await later.handle(Inbound(CALLER, f"m{seq}", "à khoan, xem lại"))
        assert shown.reply is not None
        assert "xác nhận lần nữa" in shown.reply
        again, _ = _runner(
            make_ctx, seeded_engine, _said((Intent.OTHER, 0.3)), crash="before"
        )
        seq += 1
        with pytest.raises(Crash):
            await again.handle(Inbound(CALLER, f"m{seq}", "ok shop"))

    last, llm = _runner(make_ctx, seeded_engine)
    staff = await last.handle(Inbound(CALLER, "m99", "à khoan"))

    assert staff.reply is not None
    assert "chuyển cho nhân viên" in staff.reply
    assert llm.calls == []  # staff own the newer message: no flow ran
    assert await _count(seeded_engine, DraftOrder) == 0
    assert await _count(seeded_engine, HandoffTicket) == 1
    state = await _state(seeded_engine)
    assert (state.commit, state.order) == (None, None)


@dataclass
class Unreachable:
    """The draft write times out, and the handoff fails too until ``up``."""

    inner: WriteGateway
    up: list[bool]

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        return Err(code=ErrorCode.TIMEOUT, retryable=True, message="slow")

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        if not self.up:
            return Err(code=ErrorCode.UNAVAILABLE, retryable=True, message="down")
        return await self.inner.handoff_to_staff(inp)


async def test_an_escalation_whose_handoff_fails_keeps_the_intent(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    runner, _ = _runner(
        make_ctx, seeded_engine, *_order_script(size, _said((Intent.OTHER, 0.3)))
    )
    up: list[bool] = []
    runner.writes = lambda ctx: Unreachable(RegistryWrites(ctx), up)
    await _two_turns(runner, size)

    kinds = []
    for _ in range(3):  # the third reaches the cap and tries staff, who are down
        kinds.append((await runner.handle(Inbound(CALLER, "m3", "ok shop"))).kind)
    assert kinds == ["unavailable"] * 3
    assert (await _state(seeded_engine)).commit is not None
    up.append(True)
    reached = await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    assert reached.reply is not None
    assert "chuyển cho nhân viên" in reached.reply
    assert await _count(seeded_engine, HandoffTicket) == 1
    assert (await _state(seeded_engine)).commit is None


@dataclass
class Dying:
    """Read tools that kill the run on first use."""

    inner: ToolGateway

    def __getattr__(self, name: str) -> Any:
        async def call(*args: Any, **kwargs: Any) -> Any:
            raise Crash("during the newer message")

        return call


async def test_a_retried_yes_after_a_newer_message_was_stored_reconfirms(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    size = await _in_stock_size(make_ctx)
    crashing, _ = _runner(
        make_ctx,
        seeded_engine,
        *_order_script(size, _said((Intent.OTHER, 0.3))),
        crash="before",
    )
    await _two_turns(crashing, size)
    with pytest.raises(Crash):
        await crashing.handle(Inbound(CALLER, "m3", "ok shop"))
    # m4 is stored, then its run dies before saving anything.
    newer, _ = _runner(make_ctx, seeded_engine, _said((Intent.OTHER, 0.3)))
    newer.reads = Dying
    with pytest.raises(Crash):
        await newer.handle(Inbound(CALLER, "m4", "à khoan"))

    retried, llm = _runner(make_ctx, seeded_engine)
    again = await retried.handle(Inbound(CALLER, "m3", "ok shop"))

    # The write meets the newer mark and aborts; the draft is shown again.
    assert again.reply is not None
    assert "xác nhận lần nữa" in again.reply
    assert llm.calls == []
    assert await _count(seeded_engine, DraftOrder) == 0
    state = await _state(seeded_engine)
    assert state.commit is None
    assert state.order is not None
    assert state.order.aborts == 1
