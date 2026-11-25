"""Run scenarios in process through the real turn runner (Phase 7).

Each run drives ``TurnRunner`` as the queue worker would: the runtime builders,
the seeded world, the keyword search and policy fakes, and per customer turn a
``FakeLLM`` holding exactly that turn's scripted model calls (Tier 1). What a
turn did is read from its typed outcome (``eval.actions``) and graded
(``eval.graders``); the shop's end state comes from the database.

Isolation: every run has its own page and run id, so page- and requester-scoped
limits never meet; the global turn cap is set to its maximum because every
scenario starts at the same simulated instant (one shared global window, as in
the demo). Shared by every run on one database, so a caller must clear it or
keep runs apart: lookup failures per order, the global budget window, the kill
switch (``bot_switches``) and the seeded catalog. The Tier 1 tests clear bot
data before each scenario (``seeded_engine``); ``run_all`` with ``concurrency``
above 1 is only for scenarios that share none of it.

No recorded replays exist yet: recording one needs a paid model call, so Tier 1
runs on scripts only.
"""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import Settings
from fashioncs.data import spec
from fashioncs.data.dataset import Dataset
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.models import DraftOrder, HandoffTicket
from fashioncs.engine.runner import Inbound, TurnRunner
from fashioncs.engine.takeover import release, take
from fashioncs.eval.actions import actions_of, turn_type
from fashioncs.eval.graders import ShopState, TurnRecord, Verdict, grade
from fashioncs.eval.oracle.claims import ClaimChecker
from fashioncs.eval.oracle.facts import Oracle
from fashioncs.eval.scenarios import Scenario
from fashioncs.knowledge.normalize import Teencode
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import (
    LLMClient,
    LLMRequest,
    LLMResult,
    ToolSpec,
    ToolStep,
    ToolTurn,
)
from fashioncs.runtime import build_contexts, build_runner
from fashioncs.tools.base import VerifiedCaller
from fashioncs.tools.fakes import FakePolicyLookup, FakeProductSearch

# After the simulated history (18:00 Vietnam time on AS_OF), as in the demo.
EVAL_START = spec.vn_datetime(spec.AS_OF, time(19, 0))
TURN_GAP = timedelta(seconds=60)  # between customer turns: past every debounce
EVAL_GLOBAL_TURNS = 10_000_000  # the cap's maximum: see the module docstring
STAFF_ID = "staff-eval"
BUILD_ID = "build-eval-keyword"


@dataclass
class SimClock:
    """The run's clock: it moves only when the runner moves it."""

    at: datetime

    def now(self) -> datetime:
        return self.at

    def __call__(self) -> datetime:
        return self.at


class TurnScripts:
    """An ``LLMClient`` that answers from the current turn's ``FakeLLM`` only."""

    def __init__(self) -> None:
        self.current = FakeLLM()

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        return await self.current.structured(request, schema)

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        return await self.current.text(request)

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        return await self.current.tool_step(request, tools, steps)

    async def aclose(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class EvalWorld:
    """What every run shares: the settings, the seeded database, the knowledge,
    and the oracle every rendered value is checked against (``eval.oracle``)."""

    settings: Settings
    sessions: async_sessionmaker[AsyncSession]
    knowledge: KnowledgeBase
    dataset: Dataset
    teencode: Teencode
    oracle: Oracle

    def run_settings(self) -> Settings:
        """Simulated time (``simulator``: the only mode with a clock override
        besides ``test``) and the global turn cap at its maximum; never from
        production settings (``model_copy`` skips validation, so it is checked)."""
        if self.settings.app_mode == "prod":
            raise ValueError("scenarios never run on production settings")
        return self.settings.model_copy(
            update={"app_mode": "simulator", "budget_global_turns": EVAL_GLOBAL_TURNS}
        )


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    scenario: Scenario
    conversation_id: str
    turns: tuple[TurnRecord, ...]
    shop: ShopState
    verdict: Verdict = field(compare=False)
    # Rendered values the oracle checked, by kind (``ClaimChecker.checked``).
    checked: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Conversation:
    """One run's bot side: its page, caller, clock, runner and fact checker."""

    run: str
    caller: VerifiedCaller
    conversation_id: str
    clock: SimClock
    runner: TurnRunner
    facts: ClaimChecker


def open_conversation(
    world: EvalWorld,
    caller_psid: str,
    order_id: str | None,
    llm: LLMClient,
    run: str | None = None,
    start: datetime = EVAL_START,
) -> Conversation:
    """The real turn runner on a fresh page (both tiers): the runtime builders,
    the keyword fakes, a simulated clock, the oracle's checker."""
    run = run or secrets.token_hex(8)
    page = f"eval-{run}"
    caller = VerifiedCaller("messenger", page, caller_psid)
    conversation = conversation_id_for("messenger", page, caller_psid)
    clock = SimClock(start)
    settings = world.run_settings()
    contexts = build_contexts(
        settings,
        world.sessions,
        world.knowledge,
        FakeProductSearch.from_dataset(world.dataset),
        FakePolicyLookup(),
        clock,
        BUILD_ID,
    )
    runner = build_runner(
        settings, world.sessions, llm, contexts, world.teencode, clock
    )
    facts = ClaimChecker(
        world.oracle, world.oracle.tier_of(caller_psid), order_id, caller_psid
    )
    return Conversation(run, caller, conversation, clock, runner, facts)


async def run_scenario(
    world: EvalWorld,
    scenario: Scenario,
    run: str | None = None,
    start: datetime = EVAL_START,
) -> ScenarioResult:
    """One scripted run (Tier 1): every turn, then the grade."""
    llm = TurnScripts()
    c = open_conversation(
        world,
        scenario.caller_psid,
        scenario.hidden_facts.get("order_id"),
        llm,
        run,
        start,
    )
    run, caller, conversation = c.run, c.caller, c.conversation_id
    clock, runner, facts = c.clock, c.runner, c.facts
    revealed: set[str] = set()
    events: set[str] = set()
    records = []
    for n, turn in enumerate(scenario.customer, start=1):
        calls = scenario.model.get(n, ())
        clock.at += TURN_GAP
        await _staff(world, turn.staff, conversation, clock())
        llm.current = FakeLLM(script=[call.entry() for call in calls])
        outcome = await runner.handle(Inbound(caller, f"m_{run}_{n}", turn.text))
        revealed.update(turn.reveals)
        events.update(turn.all_events())
        records.append(
            TurnRecord(
                n=n,
                text=turn.text,
                revealed=frozenset(revealed),
                events=frozenset(events),
                actions=actions_of(outcome),
                reply=outcome.reply,
                script_left=llm.current.remaining,
                extra_calls=max(0, len(llm.current.calls) - len(calls)),
                facts=tuple(facts.check(outcome.said, clock())),
                said=outcome.said,
                turn_type=turn_type(outcome),
            )
        )
    shop = await shop_state(world.sessions, conversation)
    verdict = grade(scenario, records, shop)
    checked = tuple(sorted(facts.checked.items()))
    return ScenarioResult(
        scenario, conversation, tuple(records), shop, verdict, checked
    )


async def shop_state(
    sessions: async_sessionmaker[AsyncSession], conversation_id: str
) -> ShopState:
    async with sessions() as session:
        drafts = list(
            await session.scalars(
                select(DraftOrder.payload).where(
                    DraftOrder.conversation_id == conversation_id
                )
            )
        )
        tickets = list(
            await session.execute(
                select(HandoffTicket.reason, HandoffTicket.priority).where(
                    HandoffTicket.conversation_id == conversation_id
                )
            )
        )
    written = [line for payload in drafts for line in _lines(payload)]
    lines = tuple((str(line["sku"]), int(line["qty"])) for line in written)
    prices = tuple((str(line["sku"]), int(line["final_price"])) for line in written)
    return ShopState(
        draft_lines=lines,
        handoff_reasons=tuple(sorted(reason for reason, _ in tickets)),
        priorities=tuple(sorted((reason, priority) for reason, priority in tickets)),
        draft_prices=prices,
    )


class StaffActionFailed(RuntimeError):
    """A scripted take or release did not happen: the run would grade a fiction."""


async def _staff(
    world: EvalWorld, action: str | None, conversation: str, now: datetime
) -> None:
    if action is None:
        return
    if action == "take":
        status = await take(world.sessions, conversation, STAFF_ID, now)
    else:
        status = (await release(world.sessions, conversation, STAFF_ID, now)).status
    if status != "done":
        raise StaffActionFailed(f"staff {action} returned {status}")


def _lines(payload: dict[str, Any]) -> list[dict[str, Any]]:
    result = payload.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("lines"), list):
        raise ValueError("a draft payload without result lines")
    return list(result["lines"])


async def run_all(
    world: EvalWorld, scenarios: Sequence[Scenario], concurrency: int = 1
) -> list[ScenarioResult]:
    """Every scenario, at most ``concurrency`` at once (see the docstring)."""
    if concurrency < 1:
        raise ValueError("concurrency is at least 1")
    gate = asyncio.Semaphore(concurrency)

    async def one(s: Scenario) -> ScenarioResult:
        async with gate:
            return await run_scenario(world, s)

    return list(await asyncio.gather(*(one(s) for s in scenarios)))
