"""Staff takeover, release, alerts and the complaint flow on the seeded world.

Keyless: ``FakeLLM`` scripts the understanding; the real tools and the runner's
saves run against ``fashioncs_test``. A "restart" is a fresh runner with a fresh
session factory and model on the same database.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.db.engine import create_session_factory
from fashioncs.db.models import Conversation, HandoffTicket, StaffAlert, Turn
from fashioncs.db.operations import acknowledge_alert, open_alerts
from fashioncs.engine.gateway import RegistryWrites, WriteGateway
from fashioncs.engine.runner import Inbound, TurnRunner
from fashioncs.engine.state import decode
from fashioncs.engine.takeover import may_send, release, take
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import LLMRequest, LLMResult
from fashioncs.tools.base import Err, ErrorCode, ToolContext, ToolResult, VerifiedCaller
from fashioncs.tools.draft_order import DraftOrderInput, DraftResult
from fashioncs.tools.handoff import HandoffInput, HandoffResult
from fashioncs.tools.returns import ReturnRequestInput, ReturnRequestResult
from tool_support import FIXTURE_PSID, WORLD_NOW, ContextFactory

pytestmark = pytest.mark.integration

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[2] / "knowledge" / "teencode.yaml"
)
CALLER = VerifiedCaller("messenger", "page-1", FIXTURE_PSID)
STAFF = "staff-01"


class Crash(RuntimeError):
    """Stands for the process dying at that point."""


def _said(
    *intents: tuple[Intent, float], sentiment: str = "neutral", **entities: object
) -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=n, confidence=c) for n, c in intents],
        entities=EntitiesOutput(**entities),  # type: ignore[arg-type]
        normalized_query=None,
        language="vi",
        address_form="unknown",
        sentiment=sentiment,  # type: ignore[arg-type]
        injection_suspected=False,
    )


def _complaint(**entities: object) -> UnderstandingOutput:
    return _said((Intent.COMPLAINT, 0.9), sentiment="negative", **entities)


@dataclass
class HookedLLM:
    """The scripted model, running ``hook`` before its first answer."""

    inner: FakeLLM
    hook: Callable[[], Awaitable[None]]
    fired: bool = False

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        if not self.fired:
            self.fired = True
            await self.hook()
        return await self.inner.structured(request, schema)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass
class CrashAfterHandoff:
    """The real writes, dying right after the ticket is committed."""

    inner: WriteGateway

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        return await self.inner.create_draft_order(inp)

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        await self.inner.handoff_to_staff(inp)
        raise Crash("after the ticket, before the state is saved")


def _runner(
    make_ctx: ContextFactory,
    engine: AsyncEngine,
    *script: UnderstandingOutput,
    llm: Any = None,
    writes: Callable[[ToolContext], WriteGateway] = RegistryWrites,
) -> tuple[TurnRunner, FakeLLM]:
    fake = FakeLLM(script=list(script))

    def contexts(
        conversation_id: str, inbound_hwm: int, caller: VerifiedCaller
    ) -> ToolContext:
        return make_ctx(
            psid=caller.channel_user_id,
            conversation_id=conversation_id,
            inbound_hwm=inbound_hwm,
        )

    runner = TurnRunner(
        llm=llm if llm is not None else fake,
        teencode=TEENCODE,
        sessions=create_session_factory(engine),  # fresh: nothing in memory carries
        contexts=contexts,
        clock=lambda: WORLD_NOW,
        writes=writes,
    )
    return runner, fake


async def _count(engine: AsyncEngine, model: Any) -> int:
    async with engine.connect() as conn:
        return int(await conn.scalar(select(func.count()).select_from(model)) or 0)


async def _conversation(engine: AsyncEngine) -> Conversation:
    async with create_session_factory(engine)() as session:
        row = await session.scalar(select(Conversation))
    assert row is not None
    return row


async def _replies(engine: AsyncEngine) -> int:
    async with engine.connect() as conn:
        n = await conn.scalar(select(func.count()).where(Turn.role == "bot"))
    return int(n or 0)


async def test_a_complaint_becomes_one_high_priority_ticket_and_alert(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    runner, _ = _runner(make_ctx, seeded_engine, _complaint())

    done = await runner.handle(Inbound(CALLER, "c1", "giao chậm quá, thất vọng ghê"))
    again = await runner.handle(Inbound(CALLER, "c1", "giao chậm quá, thất vọng ghê"))

    assert done.kind == "replied"
    assert done.reply is not None
    assert "xin lỗi" in done.reply
    assert "mã đơn hàng" in done.reply  # none was given: asked for
    assert "ưu tiên" in done.reply
    assert again.kind == "duplicate"
    async with create_session_factory(seeded_engine)() as session:
        tickets = list(await session.scalars(select(HandoffTicket)))
        alerts = await open_alerts(session, 10)
    assert [(t.reason, t.priority) for t in tickets] == [("complaint", "high")]
    assert "Mã đơn: chưa có" in tickets[0].summary
    assert "thất vọng" not in tickets[0].summary  # customer words stay in turns
    assert [(a.kind, a.priority, a.ticket_id) for a in alerts] == [
        ("handoff_opened", "high", tickets[0].ticket_id)
    ]
    conversation = await _conversation(seeded_engine)
    assert (conversation.takeover, conversation.takeover_source) == (True, "handoff")


async def test_staff_acknowledge_an_alert_once(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    runner, _ = _runner(make_ctx, seeded_engine, _complaint(order_id="LS-90001"))
    await runner.handle(Inbound(CALLER, "c1", "đơn LS-90001 giao sai, khiếu nại"))
    sessions = create_session_factory(seeded_engine)
    async with sessions() as session:
        (alert,) = await open_alerts(session, 10)

    async with sessions.begin() as session:
        first = await acknowledge_alert(session, alert.alert_id, STAFF, WORLD_NOW)
    async with sessions.begin() as session:
        second = await acknowledge_alert(session, alert.alert_id, STAFF, WORLD_NOW)
    async with sessions() as session:
        left = await open_alerts(session, 10)
        row = await session.get(StaffAlert, alert.alert_id)

    assert (first, second) == (True, False)
    assert left == []
    assert row is not None
    assert (row.status, row.acked_by) == ("acked", STAFF)


async def test_the_takeover_survives_a_restart_and_only_release_resumes(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    first, _ = _runner(make_ctx, seeded_engine, _complaint())
    await first.handle(Inbound(CALLER, "c1", "khiếu nại, giao sai màu"))

    restarted, llm = _runner(make_ctx, seeded_engine)  # empty script: no model call
    silent = await restarted.handle(Inbound(CALLER, "c2", "LS-90001 nha"))

    assert silent.kind == "takeover"
    assert llm.calls == []
    replies = await _replies(seeded_engine)
    conv = silent.conversation_id

    released = await release(
        create_session_factory(seeded_engine), conv, STAFF, WORLD_NOW
    )
    after, _ = _runner(make_ctx, seeded_engine, _said((Intent.SMALLTALK, 0.9)))
    back = await after.handle(Inbound(CALLER, "c3", "cảm ơn shop"))

    assert released.status == "done"
    assert back.kind == "replied"
    assert await _replies(seeded_engine) == replies + 1
    row = await _conversation(seeded_engine)
    assert (row.takeover, row.released_by) == (False, STAFF)


async def test_staff_taking_the_chat_mid_turn_withholds_the_reply(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    sessions = create_session_factory(seeded_engine)
    holder: dict[str, str] = {}

    async def staff_take() -> None:
        async with sessions() as session:
            conv = await session.scalar(select(Conversation.conversation_id))
        assert conv is not None
        holder["conv"] = conv
        assert await take(sessions, conv, STAFF, WORLD_NOW) == "done"

    fake = FakeLLM(script=[_said((Intent.ORDER_CAPTURE, 0.9), size="M")])
    runner, _ = _runner(make_ctx, seeded_engine, llm=HookedLLM(fake, staff_take))

    outcome = await runner.handle(
        Inbound(CALLER, "m1", "đặt áo khoác chần bông size M")
    )

    assert outcome.kind == "takeover"
    assert outcome.reply is None
    assert await _replies(seeded_engine) == 0
    state = decode((await _conversation(seeded_engine)).state)
    assert (state.pending_ask, state.pending_flows) == (None, ())
    async with sessions() as session:
        assert not await may_send(session, holder["conv"])


async def test_release_drops_the_question_asked_before_staff_stepped_in(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    runner, _ = _runner(
        make_ctx, seeded_engine, _said((Intent.ORDER_CAPTURE, 0.9), size="M")
    )
    asked = await runner.handle(Inbound(CALLER, "m1", "đặt áo khoác chần bông size M"))
    assert asked.reply is not None
    before = decode((await _conversation(seeded_engine)).state)
    assert before.pending_ask is not None
    sessions = create_session_factory(seeded_engine)
    assert await take(sessions, asked.conversation_id, STAFF, WORLD_NOW) == "done"

    released = await release(sessions, asked.conversation_id, STAFF, WORLD_NOW)

    assert released.dropped_ask == before.pending_ask
    after = decode((await _conversation(seeded_engine)).state)
    assert (after.pending_ask, after.pending_flows) == (None, ())


async def test_a_crash_after_the_complaint_ticket_resumes_to_one_ticket(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    def crashing(ctx: ToolContext) -> WriteGateway:
        return CrashAfterHandoff(RegistryWrites(ctx))

    dying, _ = _runner(make_ctx, seeded_engine, _complaint(), writes=crashing)
    with pytest.raises(Crash):
        await dying.handle(Inbound(CALLER, "c1", "khiếu nại, giao sai màu"))

    resumed, llm = _runner(make_ctx, seeded_engine)  # the redelivery: no model call
    done = await resumed.handle(Inbound(CALLER, "c1", "khiếu nại, giao sai màu"))

    assert done.kind == "replied"
    assert done.reply is not None
    assert "ưu tiên" in done.reply
    assert llm.calls == []
    assert await _count(seeded_engine, HandoffTicket) == 1
    assert await _count(seeded_engine, StaffAlert) == 1
    assert decode((await _conversation(seeded_engine)).state).commit is None


async def test_staff_actions_on_unknown_or_free_conversations(
    seeded_engine: AsyncEngine,
) -> None:
    sessions = create_session_factory(seeded_engine)

    assert await take(sessions, "no-such-chat", STAFF, WORLD_NOW) == "unknown"
    assert (await release(sessions, "no-such-chat", STAFF, WORLD_NOW)).status == (
        "unknown"
    )
    with pytest.raises(ValueError, match="staff id"):
        await take(sessions, "no-such-chat", "  ", WORLD_NOW)


@dataclass
class RefusingHandoff:
    """The real writes, with the handoff tool refusing for good."""

    inner: WriteGateway

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        return await self.inner.create_draft_order(inp)

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        return Err(code=ErrorCode.FORBIDDEN, message="refused", retryable=False)


async def test_a_refused_complaint_handoff_still_reaches_staff(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    def refusing(ctx: ToolContext) -> WriteGateway:
        return RefusingHandoff(RegistryWrites(ctx))

    runner, _ = _runner(make_ctx, seeded_engine, _complaint(), writes=refusing)

    done = await runner.handle(Inbound(CALLER, "c1", "khiếu nại, giao sai màu"))
    after, llm = _runner(make_ctx, seeded_engine)
    silent = await after.handle(Inbound(CALLER, "c2", "shop ơi"))

    assert done.kind == "replied"
    assert done.reply is not None
    assert "ưu tiên" in done.reply
    assert await _count(seeded_engine, HandoffTicket) == 0
    async with create_session_factory(seeded_engine)() as session:
        alerts = await open_alerts(session, 10)
    assert [(a.kind, a.priority, a.ticket_id) for a in alerts] == [
        ("handoff_failed", "high", None)
    ]
    row = await _conversation(seeded_engine)
    assert row.takeover
    assert decode(row.state).commit is None  # not stuck on the refused intent
    assert silent.kind == "takeover"
    assert llm.calls == []


async def test_a_complaint_made_while_staff_took_the_chat_says_nothing(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    sessions = create_session_factory(seeded_engine)

    async def staff_take() -> None:
        async with sessions() as session:
            conv = await session.scalar(select(Conversation.conversation_id))
        assert conv is not None
        assert await take(sessions, conv, STAFF, WORLD_NOW) == "done"

    llm = HookedLLM(FakeLLM(script=[_complaint()]), staff_take)
    runner, _ = _runner(make_ctx, seeded_engine, llm=llm)

    outcome = await runner.handle(Inbound(CALLER, "c1", "khiếu nại, giao sai màu"))

    assert outcome.kind == "takeover"  # staff hold it: even the ack stays unsent
    assert await _replies(seeded_engine) == 0
    assert await _count(seeded_engine, HandoffTicket) == 1  # the ticket is still made
    row = await _conversation(seeded_engine)
    assert (row.takeover_source, row.takeover_by) == ("staff", STAFF)
