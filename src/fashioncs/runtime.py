"""Process composition: the one model client and the channel workers (Phase 6).

``build_llm`` makes the process's single ``FallbackLLM`` from ``Settings``
(its breaker thresholds through ``from_settings``). The candidates come from the
same settings as ``BudgetLimits.models``, so the reservation always prices the
models that can actually serve a tier; the check fails loudly if they ever
disagree.

``build_contexts`` makes the per-turn ``ToolContext`` from the loaded
conversation's caller and the ports it is given; ``build_runner`` the
``TurnRunner`` over it. ``production_ports`` builds the indexed retrieval
ports and refuses to start when the live encoder or the published index is
missing or stale (``fashioncs run``); the offline demo passes the keyword
fakes instead (``fashioncs demo``), and the two never mix.

Nothing here makes a request: the Anthropic client and the Graph client open
no connection until a call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import httpx2
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.channels.graph import GraphApi
from fashioncs.channels.graph_http import HttpGraph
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
from fashioncs.knowledge.normalize import Teencode, load_teencode
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.llm.anthropic_client import AnthropicLLM
from fashioncs.llm.budget import BudgetLimits
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import LLMClient, Tier
from fashioncs.llm.pricing import load_prices
from fashioncs.retrieval.adapters import IndexedPolicyLookup, IndexedProductSearch
from fashioncs.retrieval.generations import generation_1
from fashioncs.retrieval.indexer import load_style_facts, plan_build
from fashioncs.retrieval.ops import make_encoder
from fashioncs.retrieval.search import IndexNotReady, Retriever, read_pin
from fashioncs.scheduler import Job, LoopIntervals, Scheduler
from fashioncs.tools.base import Clock, ToolContext, ToolLimits, VerifiedCaller
from fashioncs.tools.ports import PolicyLookup, ProductSearch

ANTHROPIC = "anthropic"


def candidates(settings: Settings) -> list[Candidate]:
    """The model clients in fallback order (one provider today)."""
    return [Candidate(ANTHROPIC, AnthropicLLM(settings))]


def build_llm(
    settings: Settings, make: Callable[[Settings], list[Candidate]] = candidates
) -> FallbackLLM:
    """The process's one model client; refuses a tier the budget cannot price."""
    chain = make(settings)
    models = BudgetLimits.from_settings(settings).models
    for c in chain:
        for tier in (Tier.FAST, Tier.STRONG):
            served = _model_for(c.client, tier)
            if served is not None and served not in models[tier]:
                raise ValueError(
                    f"{c.name} serves {tier.value} with an unbudgeted model"
                )
    return FallbackLLM.from_settings(chain, settings)


def _model_for(client: LLMClient, tier: Tier) -> str | None:
    pick = getattr(client, "model_for", None)
    return pick(tier) if callable(pick) else None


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


# A probe query: the encoder must load and embed before anything is served.
ENCODER_PROBE = "áo khoác"


async def production_ports(
    sessions: async_sessionmaker[AsyncSession],
    knowledge: KnowledgeBase,
    teencode_path: Path,
    root: Path,
) -> tuple[ProductSearch, PolicyLookup, str]:
    """The indexed retrieval ports and the build they read; fails loudly.

    The live encoder must load (its model is never downloaded here) and the
    published index must be the build the current knowledge and catalog make:
    a missing or stale index is a refusal to start, never a keyword fallback.
    """
    generation = generation_1()
    generation.require_tuned()
    encoder = make_encoder(generation, "live", root)
    await asyncio.to_thread(encoder.encode, [ENCODER_PROBE], "query")
    async with sessions() as session:
        facts = await load_style_facts(session)
        pin = await read_pin(session)
    plan = plan_build(knowledge, facts, generation, teencode_path)
    if pin.build_id != plan.build_id:
        raise IndexNotReady("the published index is stale; run `fashioncs index`")
    known_codes = frozenset(f.style_code for f in facts)  # the served catalog's
    retriever = Retriever(
        generation, encoder, load_teencode(teencode_path), known_codes
    )
    return (
        IndexedProductSearch(retriever, plan.catalog_hash),
        IndexedPolicyLookup(retriever, plan.knowledge_hash),
        plan.build_id,
    )


def build_http_graph(settings: Settings) -> HttpGraph:
    """The real Send API client; it opens no connection until a send.

    ``trust_env=False``: no proxy or certificate setting from the environment
    decides where the page token goes.
    """
    client = httpx2.AsyncClient(
        timeout=settings.graph_timeout_seconds,
        follow_redirects=False,
        trust_env=False,
    )
    return HttpGraph(client, settings.graph_api_version, settings.graph_timeout_seconds)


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
