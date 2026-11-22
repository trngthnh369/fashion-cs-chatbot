"""The cost cap, the model-failure reactions and the write gate on the seeded world.

Keyless: ``FakeLLM`` scripts the understanding and raises each provider error;
``NoModel`` fails the test on any model call. Reservations are priced at the
configured models' rates, so a tiny cap refuses even though ``fake-llm`` costs 0.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langgraph.errors import NodeCancelledError
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset
from fashioncs.data.load import load_dataset
from fashioncs.db.budget import BudgetRefused, Scope, consume_turn, reserve, settle
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.engine import create_session_factory
from fashioncs.db.guards import GLOBAL_SCOPE
from fashioncs.db.models import (
    BudgetTurn,
    BudgetWindow,
    Conversation,
    DraftOrder,
    HandoffTicket,
    StaffAlert,
    Turn,
)
from fashioncs.engine import write_gate
from fashioncs.engine.gateway import RegistryWrites
from fashioncs.engine.runner import Inbound, TurnRunner
from fashioncs.engine.state import decode
from fashioncs.engine.takeover import release, set_bot
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.engine.write_gate import GatedWrites, WriteHeld
from fashioncs.guards.pre import GuardLimits
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm import budget as budget_module
from fashioncs.llm.budget import BudgetLimits
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import (
    LLMBadRequest,
    LLMInvalidOutput,
    LLMOverloaded,
    LLMRateLimited,
    LLMRefused,
    LLMRequest,
    LLMResult,
    LLMTimeout,
    Usage,
)
from fashioncs.llm.pricing import cost_usd, load_prices
from fashioncs.tools.base import Ok, ToolContext, VerifiedCaller
from fashioncs.tools.handoff import HandoffInput, HandoffReason, Priority
from tool_support import FIXTURE_PSID, WORLD_NOW, ContextFactory

pytestmark = pytest.mark.integration

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[2] / "knowledge" / "teencode.yaml"
)
CALLER = VerifiedCaller("messenger", "page-1", FIXTURE_PSID)
STAFF = "staff-01"
SETTINGS = Settings(_env_file=None)
BUDGET = BudgetLimits.from_settings(SETTINGS)
GUARDS = GuardLimits.from_settings(SETTINGS)
CONTACT = "Lan, 0912345678, 12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh"


class NoModel:
    async def structured(self, request: LLMRequest, schema: Any) -> Any:
        raise AssertionError("this turn must not call the model")

    async def text(self, request: LLMRequest) -> Any:
        raise AssertionError("this turn must not call the model")

    async def tool_step(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("this turn must not call the model")

    async def aclose(self) -> None:
        return None


@dataclass
class HookOnCall:
    """The scripted model, running ``hook`` before its ``n``-th answer."""

    inner: FakeLLM
    n: int
    hook: Callable[[], Awaitable[None]]
    seen: int = 0

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        self.seen += 1
        if self.seen == self.n:
            await self.hook()
        return await self.inner.structured(request, schema)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _said(*intents: tuple[Intent, float], **entities: object) -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=n, confidence=c) for n, c in intents],
        entities=EntitiesOutput(**entities),  # type: ignore[arg-type]
        normalized_query=None,
        language="vi",
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
    )


def _hello() -> UnderstandingOutput:
    return _said((Intent.SMALLTALK, 0.9))


@dataclass
class Setup:
    make_ctx: ContextFactory
    engine: AsyncEngine

    def runner(
        self,
        *script: Any,
        llm: Any = None,
        budget: BudgetLimits = BUDGET,
        callers: tuple[VerifiedCaller, ...] = (CALLER,),
    ) -> tuple[TurnRunner, FakeLLM]:
        fake = FakeLLM(script=list(script))
        by_conversation = {
            conversation_id_for(c.channel, c.page_id, c.channel_user_id): c
            for c in callers
        }

        def contexts(
            conversation_id: str, inbound_hwm: int, caller: VerifiedCaller
        ) -> ToolContext:
            assert caller == by_conversation[conversation_id]  # the runner's
            return self.make_ctx(
                psid=caller.channel_user_id,
                conversation_id=conversation_id,
                inbound_hwm=inbound_hwm,
                page_id=caller.page_id,
            )

        runner = TurnRunner(
            llm=llm if llm is not None else fake,
            teencode=TEENCODE,
            sessions=create_session_factory(self.engine),
            contexts=contexts,
            clock=lambda: WORLD_NOW,
            limits=GUARDS,
            budget=budget,
        )
        return runner, fake


@pytest.fixture
def setup(make_ctx: ContextFactory, seeded_engine: AsyncEngine) -> Setup:
    return Setup(make_ctx, seeded_engine)


def _conv(caller: VerifiedCaller = CALLER) -> str:
    return conversation_id_for(caller.channel, caller.page_id, caller.channel_user_id)


async def _rows(engine: AsyncEngine, model: Any, *where: Any) -> list[Any]:
    async with create_session_factory(engine)() as session:
        return list(await session.scalars(select(model).where(*where)))


async def _count(engine: AsyncEngine, model: Any, *where: Any) -> int:
    async with engine.connect() as conn:
        query = select(func.count()).select_from(model).where(*where)
        return int(await conn.scalar(query) or 0)


async def _kinds(engine: AsyncEngine) -> list[str]:
    return sorted(a.kind for a in await _rows(engine, StaffAlert))


async def _window(engine: AsyncEngine, scope: str) -> BudgetWindow:
    (row,) = await _rows(engine, BudgetWindow, BudgetWindow.scope == scope)
    return row


def _scopes(conv: Decimal, page: Decimal, turns: int = 100) -> tuple[Scope, ...]:
    hour = BUDGET.page_window
    return (
        Scope("conversation:cv-1", conv, BUDGET.conversation_window),
        Scope("page:page-1", page, hour, turns),
        Scope(GLOBAL_SCOPE, Decimal("100"), hour, turns),
    )


# --- the ledger ------------------------------------------------------------------


async def test_a_reservation_settles_to_the_actual_cost(setup: Setup) -> None:
    sessions = create_session_factory(setup.engine)
    scopes = _scopes(Decimal("1"), Decimal("1"))

    hold = await reserve(sessions, scopes, Decimal("0.3"), WORLD_NOW)
    held = await _window(setup.engine, "conversation:cv-1")
    await settle(sessions, hold, Decimal("0.1"))
    settled = await _window(setup.engine, "conversation:cv-1")

    assert (held.reserved_usd, held.spent_usd) == (Decimal("0.3"), Decimal("0"))
    assert (settled.reserved_usd, settled.spent_usd) == (Decimal("0"), Decimal("0.1"))
    assert (await _window(setup.engine, GLOBAL_SCOPE)).spent_usd == Decimal("0.1")


async def test_a_refusal_on_one_scope_reserves_on_none(setup: Setup) -> None:
    sessions = create_session_factory(setup.engine)
    scopes = _scopes(Decimal("1"), Decimal("0.2"))

    with pytest.raises(BudgetRefused) as refused:
        await reserve(sessions, scopes, Decimal("0.3"), WORLD_NOW)

    assert refused.value.scope == "page:page-1"
    assert await _count(setup.engine, BudgetWindow, BudgetWindow.reserved_usd > 0) == 0


async def test_concurrent_reservations_never_pass_the_cap(setup: Setup) -> None:
    sessions = create_session_factory(setup.engine)
    scopes = _scopes(Decimal("0.5"), Decimal("100"))

    async def one() -> bool:
        try:
            await reserve(sessions, scopes, Decimal("0.1"), WORLD_NOW)
        except BudgetRefused:
            return False
        return True

    results = await asyncio.gather(*(one() for _ in range(12)))

    assert results.count(True) == 5
    row = await _window(setup.engine, "conversation:cv-1")
    assert row.reserved_usd == Decimal("0.5")


async def test_a_turn_is_counted_once_per_message_and_not_when_refused(
    setup: Setup,
) -> None:
    sessions = create_session_factory(setup.engine)
    scopes = _scopes(Decimal("1"), Decimal("1"), turns=1)

    await consume_turn(sessions, "cv-1", 1, scopes, WORLD_NOW)
    await consume_turn(sessions, "cv-1", 1, scopes, WORLD_NOW)  # a redelivery
    with pytest.raises(BudgetRefused):
        await consume_turn(sessions, "cv-1", 2, scopes, WORLD_NOW)

    assert (await _window(setup.engine, "page:page-1")).turns == 1
    seqs = [t.inbound_seq for t in await _rows(setup.engine, BudgetTurn)]
    assert seqs == [1]  # the refused message left no row


# --- the runner: settle, cost cap, shared budgets --------------------------------


async def test_a_turn_settles_its_reservations(setup: Setup) -> None:
    runner, _ = setup.runner(_hello())

    await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    row = await _window(setup.engine, f"conversation:{_conv()}")
    assert row.reserved_usd == 0  # settled: fake-llm costs 0
    assert row.spent_usd == 0


@pytest.mark.parametrize(
    ("error", "billed"), [(LLMTimeout("slow"), True), (LLMRateLimited("429"), False)]
)
async def test_a_failed_call_settles_at_the_worst_case_unless_unbilled(
    setup: Setup, error: Exception, billed: bool
) -> None:
    runner, _ = setup.runner(error)

    await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    row = await _window(setup.engine, f"conversation:{_conv()}")
    assert row.reserved_usd == 0
    assert (row.spent_usd > 0) is billed


async def test_the_conversation_cap_hands_off_without_a_model_call(
    setup: Setup,
) -> None:
    tiny = replace(BUDGET, conversation_usd=Decimal("0.000001"))
    runner, _ = setup.runner(llm=NoModel(), budget=tiny)

    outcome = await runner.handle(Inbound(CALLER, "m1", "áo sơ mi còn size M không"))

    assert outcome.reaction == "cost_cap"
    assert outcome.reply is not None
    assert "nhân viên" in outcome.reply
    tickets = await _rows(setup.engine, HandoffTicket)
    assert [(t.reason, t.priority) for t in tickets] == [("cost_cap", "normal")]
    assert "áo sơ mi" not in tickets[0].summary


async def test_a_spent_page_turn_budget_answers_with_one_alert_and_no_ticket(
    setup: Setup,
) -> None:
    one_turn = replace(BUDGET, page_turns=1)
    others = tuple(
        VerifiedCaller("messenger", "page-1", f"7000000000000{n}") for n in range(2)
    )
    runner, fake = setup.runner(_hello(), budget=one_turn, callers=(CALLER, *others))

    first = await runner.handle(Inbound(CALLER, "m1", "chào shop"))
    later = [
        await runner.handle(Inbound(c, f"x{n}", "chào shop"))
        for n, c in enumerate(others)
    ]

    assert first.reaction is None
    assert [o.reaction for o in later] == ["shared_budget", "shared_budget"]
    assert all(o.reply is not None and "phản hồi" in o.reply for o in later)
    assert len(fake.calls) == 1
    assert await _kinds(setup.engine) == ["budget_exhausted"]
    assert await _count(setup.engine, HandoffTicket) == 0
    assert await _count(setup.engine, Conversation, Conversation.takeover) == 0


# --- the runner: model failures --------------------------------------------------


async def test_an_outage_answers_with_the_template_and_one_page_alert(
    setup: Setup,
) -> None:
    other = VerifiedCaller("messenger", "page-1", "70000000000099")
    runner, _ = setup.runner(
        LLMOverloaded("busy"), LLMOverloaded("busy"), callers=(CALLER, other)
    )

    first = await runner.handle(Inbound(CALLER, "m1", "áo này còn không"))
    second = await runner.handle(Inbound(other, "m1", "áo này còn không"))

    assert (first.reaction, second.reaction) == ("outage", "outage")
    assert first.reply is not None
    assert "phản hồi" in first.reply
    assert "nói lại" not in first.reply  # not the clarifying question
    assert await _kinds(setup.engine) == ["llm_unavailable"]
    assert await _count(setup.engine, HandoffTicket) == 0
    assert await _count(setup.engine, Conversation, Conversation.takeover) == 0


async def test_an_open_breaker_reaches_no_model(setup: Setup) -> None:
    inner = FakeLLM(script=[LLMOverloaded("busy")])
    breaker = FallbackLLM([Candidate("a", inner)], failure_threshold=1, cooldown_s=600)
    runner, _ = setup.runner(llm=breaker)

    await runner.handle(Inbound(CALLER, "m1", "áo này còn không"))
    outcome = await runner.handle(Inbound(CALLER, "m2", "còn không shop"))

    assert breaker.is_open()
    assert outcome.reaction == "outage"
    assert len(inner.calls) == 1


async def test_a_model_refusal_hands_off(setup: Setup) -> None:
    runner, _ = setup.runner(LLMRefused("no"))

    outcome = await runner.handle(Inbound(CALLER, "m1", "áo này còn không"))

    assert outcome.reaction == "model_refused"
    assert outcome.reply is not None
    assert "nhân viên" in outcome.reply
    tickets = await _rows(setup.engine, HandoffTicket)
    assert [t.reason for t in tickets] == ["model_refused"]


async def test_an_invalid_output_is_retried_once_end_to_end(setup: Setup) -> None:
    runner, fake = setup.runner(LLMInvalidOutput("bad"), _hello())

    outcome = await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    assert (outcome.kind, outcome.reaction) == ("replied", None)
    assert len(fake.calls) == 2


# --- the write gate --------------------------------------------------------------


async def _in_stock_size(make_ctx: ContextFactory) -> str:
    from fashioncs.tools.stock import CheckStockInput, StockStatus, check_stock

    ctx = make_ctx()
    for size in ("M", "L", "S", "XL"):
        stock = await check_stock(CheckStockInput(sku=f"OT007-BLK-{size}"), ctx)
        if isinstance(stock, Ok) and stock.data.online_status is not StockStatus.OUT:
            return size
    pytest.skip("no OT007 black size in stock online in the seeded world")


def _order(size: str) -> list[UnderstandingOutput]:
    return [
        _said((Intent.ORDER_CAPTURE, 0.9), size=size),
        _said(
            (Intent.ORDER_CAPTURE, 0.9),
            name="Lan",
            phone="0912345678",
            address="12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh",
        ),
        _said((Intent.OTHER, 0.3)),
    ]


async def test_the_kill_switch_holds_a_confirmed_draft_until_it_is_back_on(
    setup: Setup,
) -> None:
    size = await _in_stock_size(setup.make_ctx)
    sessions = create_session_factory(setup.engine)

    async def off() -> None:
        await set_bot(sessions, GLOBAL_SCOPE, True, STAFF, WORLD_NOW)

    hooked = HookOnCall(FakeLLM(script=_order(size)), 3, off)
    runner, _ = setup.runner(llm=hooked)
    await runner.handle(Inbound(CALLER, "m1", f"đặt áo khoác chần bông size {size}"))
    await runner.handle(Inbound(CALLER, "m2", CONTACT))

    held = await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    assert held.commit is not None
    assert held.commit.status == "held"
    assert held.reply is None
    assert await _count(setup.engine, DraftOrder) == 0
    (row,) = await _rows(setup.engine, Conversation)
    intent = decode(row.state).commit
    assert intent is not None
    assert intent.attempts == 0  # held is not an attempt

    await set_bot(sessions, GLOBAL_SCOPE, False, STAFF, WORLD_NOW)
    again, _ = setup.runner(llm=NoModel())
    assert await _kinds(setup.engine) == []  # the kill switch hold stays silent
    done = await again.handle(Inbound(CALLER, "m3", "ok shop"))  # the job's retry

    assert done.commit is not None
    assert done.commit.status == "done"
    assert await _count(setup.engine, DraftOrder) == 1


class OpenBreaker:
    def is_open(self) -> bool:
        return True


async def test_an_open_breaker_holds_a_draft_but_never_a_handoff(
    setup: Setup,
) -> None:
    ctx = setup.make_ctx(conversation_id=_conv())
    sessions = create_session_factory(setup.engine)
    runner, _ = setup.runner(_hello())
    await runner.handle(Inbound(CALLER, "m1", "chào shop"))  # the conversation row
    gated = GatedWrites(RegistryWrites(ctx), sessions, "page-1", OpenBreaker())
    ticket = HandoffInput(
        reason_code=HandoffReason.CUSTOMER_REQUEST,
        priority=Priority.NORMAL,
        summary="Khách cần nhân viên.",
        draft_id=None,
        transcript_ref=f"conversation:{_conv()}@1",
    )

    with pytest.raises(WriteHeld) as held:
        await gated.create_draft_order(None)  # type: ignore[arg-type]
    made = await gated.handoff_to_staff(ticket)

    assert held.value.by == "breaker"
    assert isinstance(made, Ok)
    assert await _count(setup.engine, HandoffTicket) == 1


# --- the cut turn ----------------------------------------------------------------


async def test_a_cut_message_keeps_its_original_length(setup: Setup) -> None:
    runner, _ = setup.runner(_hello(), _hello())
    long = "áo sơ mi trắng " * 300

    await runner.handle(Inbound(CALLER, "m1", long))
    await runner.handle(Inbound(CALLER, "m2", "chào shop"))

    turns = await _rows(setup.engine, Turn, Turn.role == "customer")
    by_id = {t.inbound_id: t for t in turns}
    assert len(by_id["m1"].text) == GUARDS.scan_max_chars
    assert by_id["m1"].original_length == len(long)
    assert by_id["m2"].original_length is None


# --- after the review ------------------------------------------------------------


@pytest.mark.parametrize("error", [LLMOverloaded("529"), LLMBadRequest("401")])
async def test_an_unbilled_provider_failure_spends_nothing(
    setup: Setup, error: Exception
) -> None:
    runner, _ = setup.runner(error)

    await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    row = await _window(setup.engine, f"conversation:{_conv()}")
    assert (row.reserved_usd, row.spent_usd) == (0, 0)


async def test_a_rejected_request_reaches_staff_as_an_outage(setup: Setup) -> None:
    runner, _ = setup.runner(LLMBadRequest("invalid x-api-key"))

    outcome = await runner.handle(Inbound(CALLER, "m1", "áo này còn không"))

    assert outcome.reaction == "outage"
    assert await _kinds(setup.engine) == ["llm_unavailable"]


async def test_one_outage_alert_counts_every_message_it_stands_for(
    setup: Setup,
) -> None:
    runner, _ = setup.runner(*(LLMOverloaded("busy") for _ in range(3)))

    for n in range(3):
        await runner.handle(Inbound(CALLER, f"m{n}", "áo này còn không"))

    (alert,) = await _rows(setup.engine, StaffAlert)
    assert (alert.kind, alert.subject, alert.failures) == (
        "llm_unavailable",
        "page-1",
        3,
    )


@dataclass
class PricedLLM:
    """Answers like the scripted model, but reports a priced, nonzero usage."""

    inner: FakeLLM
    usage: Usage

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        result = await self.inner.structured(request, schema)
        return LLMResult(content=result.content, usage=self.usage)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


async def test_a_priced_call_settles_at_its_usage_cost(setup: Setup) -> None:
    usage = Usage(
        input_tokens=1200,
        output_tokens=150,
        cache_read_tokens=3000,
        cache_write_tokens=0,
        model=SETTINGS.llm_fast_model,
        latency_ms=400,
    )
    runner, _ = setup.runner(llm=PricedLLM(FakeLLM(script=[_hello()]), usage))

    await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    row = await _window(setup.engine, f"conversation:{_conv()}")
    assert row.reserved_usd == 0
    assert row.spent_usd == cost_usd(usage, load_prices())
    assert row.spent_usd > 0


class Cancelled:
    async def structured(self, request: LLMRequest, schema: Any) -> Any:
        raise asyncio.CancelledError

    async def aclose(self) -> None:
        return None


async def test_a_cancelled_call_settles_at_its_worst_case(setup: Setup) -> None:
    runner, _ = setup.runner(llm=Cancelled())

    # LangGraph turns a node's cancellation into ``NodeCancelledError``.
    with pytest.raises((asyncio.CancelledError, NodeCancelledError)):
        await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    row = await _window(setup.engine, f"conversation:{_conv()}")
    assert row.reserved_usd == 0
    assert row.spent_usd > 0  # nothing leaks: the hold became spend


async def test_a_failed_settle_never_loses_the_answer(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*args: object, **kwargs: object) -> None:
        raise OperationalError("UPDATE", {}, Exception("connection lost"))

    monkeypatch.setattr(budget_module, "settle", broken)
    runner, _ = setup.runner(_hello())

    outcome = await runner.handle(Inbound(CALLER, "m1", "chào shop"))

    assert outcome.kind == "replied"
    row = await _window(setup.engine, f"conversation:{_conv()}")
    assert row.reserved_usd > 0  # the recorded bound: one call's worst case


async def test_an_open_breaker_holds_the_confirmed_draft_through_the_runner(
    setup: Setup,
) -> None:
    size = await _in_stock_size(setup.make_ctx)
    runner, _ = setup.runner(*_order(size))
    runner.breaker = OpenBreaker()
    await runner.handle(Inbound(CALLER, "m1", f"đặt áo khoác chần bông size {size}"))
    await runner.handle(Inbound(CALLER, "m2", CONTACT))

    held = await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    assert held.commit is not None
    assert held.commit.status == "held"
    assert held.reply is not None
    assert "sẽ xác nhận lại" in held.reply  # received, never "done"
    assert await _count(setup.engine, DraftOrder) == 0
    (row,) = await _rows(setup.engine, Conversation)
    intent = decode(row.state).commit
    assert intent is not None
    assert intent.attempts == 0
    (alert,) = await _rows(setup.engine, StaffAlert)
    assert (alert.kind, alert.subject, alert.failures) == ("write_held", "page-1", 1)

    # A newer message still meets the hold: told again in its own language, and
    # the one alert counts it.
    again = await runner.handle(Inbound(CALLER, "m4", "hello, any news on my order?"))

    assert again.reply is not None
    assert "confirm it with you later" in again.reply
    (alert,) = await _rows(setup.engine, StaffAlert)
    assert alert.failures == 2
    assert await _count(setup.engine, DraftOrder) == 0


async def test_the_jobs_retry_of_a_held_write_says_nothing_more(setup: Setup) -> None:
    size = await _in_stock_size(setup.make_ctx)
    runner, _ = setup.runner(*_order(size))
    runner.breaker = OpenBreaker()
    await runner.handle(Inbound(CALLER, "m1", f"đặt áo khoác chần bông size {size}"))
    await runner.handle(Inbound(CALLER, "m2", CONTACT))
    await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    retry = await runner.handle(Inbound(CALLER, "m3", "ok shop"))

    assert retry.commit is not None
    assert retry.commit.status == "held"
    assert retry.reply is None
    (alert,) = await _rows(setup.engine, StaffAlert)
    assert alert.failures == 2


async def test_an_outage_keeps_the_conversations_language(setup: Setup) -> None:
    english = _hello().model_copy(update={"language": "en"})
    runner, _ = setup.runner(english, LLMOverloaded("busy"))

    await runner.handle(Inbound(CALLER, "m1", "hello, do you have this shirt"))
    outcome = await runner.handle(Inbound(CALLER, "m2", "con hang khong shop"))

    assert outcome.reaction == "outage"
    assert outcome.reply is not None
    assert "get back to you" in outcome.reply


# --- the fix pass ----------------------------------------------------------------


async def test_a_forced_reseed_lets_a_restarted_seq_count_its_turn(
    setup: Setup, dataset: Dataset
) -> None:
    sessions = create_session_factory(setup.engine)
    scopes = _scopes(Decimal("1"), Decimal("1"))
    await consume_turn(sessions, "cv-1", 1, scopes, WORLD_NOW)

    await load_dataset(setup.engine, dataset, force=True)
    await consume_turn(sessions, "cv-1", 1, scopes, WORLD_NOW)  # seq restarted

    assert (await _window(setup.engine, "page:page-1")).turns == 2


async def test_a_released_chat_over_its_cap_goes_back_on_its_open_ticket(
    setup: Setup,
) -> None:
    tiny = replace(BUDGET, conversation_usd=Decimal("0.000001"))
    runner, _ = setup.runner(llm=NoModel(), budget=tiny)
    sessions = create_session_factory(setup.engine)
    await runner.handle(Inbound(CALLER, "m1", "áo sơ mi còn size M không"))
    assert (await release(sessions, _conv(), STAFF, WORLD_NOW)).status == "done"

    again = await runner.handle(Inbound(CALLER, "m2", "còn không shop"))

    assert again.reaction == "cost_cap"
    assert again.reply is not None
    assert "nhân viên" in again.reply
    (row,) = await _rows(setup.engine, Conversation)
    assert row.takeover
    # One cap ticket per conversation and window: the open one is reused.
    (ticket,) = await _rows(setup.engine, HandoffTicket)
    assert await _kinds(setup.engine) == ["cost_cap_returned", "handoff_opened"]

    assert (await release(sessions, _conv(), STAFF, WORLD_NOW)).status == "done"
    third = await runner.handle(Inbound(CALLER, "m3", "shop ơi"))

    assert third.reaction == "cost_cap"
    assert await _count(setup.engine, HandoffTicket) == 1
    (back,) = await _rows(
        setup.engine, StaffAlert, StaffAlert.kind == "cost_cap_returned"
    )
    assert (back.subject, back.failures) == (ticket.ticket_id, 2)  # re-alert once


@dataclass
class CountingWrites:
    calls: int = 0

    async def create_draft_order(self, inp: Any) -> Any:
        self.calls += 1

    async def create_return_request(self, inp: Any) -> Any:
        self.calls += 1

    async def handoff_to_staff(self, inp: Any) -> Any:
        self.calls += 1


async def test_a_failed_kill_switch_read_writes_nothing(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unreadable(*args: Any) -> bool:
        raise OperationalError("SELECT", {}, Exception("db down"))

    monkeypatch.setattr(write_gate, "bot_disabled", unreadable)
    inner = CountingWrites()
    sessions = create_session_factory(setup.engine)
    gated = GatedWrites(inner, sessions, "page-1", None)  # type: ignore[arg-type]

    with pytest.raises(OperationalError):
        await gated.create_draft_order(None)  # type: ignore[arg-type]
    with pytest.raises(OperationalError):
        await gated.create_return_request(None)  # type: ignore[arg-type]

    assert inner.calls == 0


async def test_an_english_first_message_gets_the_english_outage_template(
    setup: Setup,
) -> None:
    runner, _ = setup.runner(LLMOverloaded("busy"))

    outcome = await runner.handle(
        Inbound(CALLER, "m1", "hello, do you have this jacket in size L")
    )

    assert outcome.reaction == "outage"
    assert outcome.reply is not None
    assert "get back to you" in outcome.reply
