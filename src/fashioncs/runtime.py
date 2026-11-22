"""Process composition over the ports it is given (Phase 6).

``build_contexts`` makes the per-turn ``ToolContext`` from the loaded
conversation's caller and the ports it is given; ``build_runner`` the
``TurnRunner`` over it; ``build_worker``, ``build_sender`` and ``build_jobs``
the loop's parts, every limit from ``Settings``.

The real ports (model client, Graph client, indexed retrieval) are built in
``production`` (``fashioncs run``); the offline demo and the tests pass fakes
(``fashioncs demo``), and the two never mix. Nothing here imports the model
SDK, the encoder runtime or our Graph client (``tests/unit/test_production.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.channels.graph import GraphApi
from fashioncs.channels.sender import (
    Sender,
    SendLimits,
    Typing,
    UnconfirmedLimits,
    report_unconfirmed,
)
from fashioncs.config import Settings
from fashioncs.data.dataset import vn_date
from fashioncs.db.conversations import conversation_id_for
from fashioncs.engine.run_types import Contexts
from fashioncs.engine.runner import TurnRunner
from fashioncs.guards.pre import GuardLimits
from fashioncs.guards.stale import sweep
from fashioncs.ingress.worker import Worker, WorkerLimits
from fashioncs.knowledge.normalize import Teencode
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.llm.budget import BudgetLimits
from fashioncs.llm.port import LLMClient
from fashioncs.llm.pricing import load_prices
from fashioncs.scheduler import Job, LoopIntervals, Scheduler
from fashioncs.tools.base import Clock, ToolContext, ToolLimits, VerifiedCaller
from fashioncs.tools.ports import PolicyLookup, ProductSearch


def build_contexts(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    knowledge: KnowledgeBase,
    search: ProductSearch,
    policy: PolicyLookup,
    clock: Clock,
    build_id: str,
) -> Contexts:
    """The turn's tool context: the caller is the loaded conversation's.

    A conversation id is the hash of its channel, page and customer, so a
    caller that is not the conversation's own is refused here, not trusted.
    """
    limits = ToolLimits.from_settings(settings)

    def contexts(
        conversation_id: str, inbound_hwm: int, caller: VerifiedCaller
    ) -> ToolContext:
        channel, page, user = caller.channel, caller.page_id, caller.channel_user_id
        if conversation_id_for(channel, page, user) != conversation_id:
            raise ValueError("the caller is not this conversation's customer")
        return ToolContext(
            app_mode=settings.app_mode,
            sessions=sessions,
            clock=clock,
            conversation_id=conversation_id,
            caller=caller,
            knowledge=knowledge,
            policy=PolicyContext.general(knowledge, vn_date(clock.now())),
            build_id=build_id,
            inbound_hwm=inbound_hwm,
            limits=limits,
            product_search=search,
            policy_lookup=policy,
        )

    return contexts


def build_runner(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    llm: LLMClient,
    contexts: Contexts,
    teencode: Teencode,
    clock: Callable[[], datetime],
) -> TurnRunner:
    """The turn runner, every limit from ``settings`` (none from the process)."""
    return TurnRunner(
        llm=llm,
        teencode=teencode,
        sessions=sessions,
        contexts=contexts,
        clock=clock,
        limits=GuardLimits.from_settings(settings),
        budget=BudgetLimits.from_settings(settings),
        prices=load_prices(settings.prices_path),
        held_retry=timedelta(seconds=settings.held_retry_seconds),
        held_bound=timedelta(minutes=settings.held_write_max_minutes),
    )


def build_jobs(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    worker: Worker,
    sender: Sender,
    clock: Callable[[], datetime],
) -> list[Job]:
    """The loop's jobs: worker, sender, and each sweep on its own."""
    intervals = LoopIntervals.from_settings(settings)
    guards = GuardLimits.from_settings(settings)
    unconfirmed = UnconfirmedLimits.from_settings(settings)

    async def work() -> bool:
        return await worker.run_once() is not None

    async def send() -> bool:
        return await sender.run_once() is not None

    async def stale() -> bool:
        await sweep(sessions, clock(), guards)
        return False  # a sweep is done for now: it waits its interval

    async def report() -> bool:
        await report_unconfirmed(sessions, clock(), unconfirmed)
        return False

    return [
        Job("worker", work, intervals.idle),
        Job("sender", send, intervals.idle),
        Job("stale_sweep", stale, intervals.sweep),
        Job("unconfirmed_sweep", report, intervals.sweep),
    ]


def build_scheduler(settings: Settings, jobs: list[Job]) -> Scheduler:
    intervals = LoopIntervals.from_settings(settings)
    return Scheduler(jobs, intervals.backoff, intervals.failure_limit)


def build_worker(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    runner: TurnRunner,
    clock: Callable[[], datetime],
    graph: GraphApi | None = None,
) -> Worker:
    """The ingress worker; with ``graph`` it also shows ``typing_on``."""
    tokens = dict(settings.messenger_page_tokens)
    typing = None
    if graph is not None:
        window = SendLimits.from_settings(settings).window
        typing = Typing(sessions, graph, tokens, window, clock)
    return Worker(
        sessions,
        runner,
        frozenset(tokens),
        WorkerLimits.from_settings(settings),
        clock,
        typing=typing,
        app_id=settings.messenger_app_id,
        staff_app_ids=frozenset(settings.messenger_staff_app_ids),
    )


def build_sender(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    graph: GraphApi,
    clock: Callable[[], datetime],
) -> Sender:
    return Sender(
        sessions,
        graph,
        dict(settings.messenger_page_tokens),
        SendLimits.from_settings(settings),
        clock,
    )
