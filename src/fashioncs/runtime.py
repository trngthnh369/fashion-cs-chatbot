"""Process composition: the one model client and the channel workers (Phase 6).

``build_llm`` makes the process's single ``FallbackLLM`` from ``Settings``
(its breaker thresholds through ``from_settings``). The candidates come from the
same settings as ``BudgetLimits.models``, so the reservation always prices the
models that can actually serve a tier; the check fails loudly if they ever
disagree.

The production tool wiring (retrieval adapters and encoders behind
``ToolContext``) does not exist in ``src`` yet, so ``build_worker`` takes the
runner it drives; no command starts a worker yet. Nothing here makes a request:
the Anthropic client and the Graph client open no connection until a call.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import httpx2
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.channels.graph import GraphApi
from fashioncs.channels.graph_http import HttpGraph
from fashioncs.channels.sender import Sender, SendLimits, Typing
from fashioncs.config import Settings
from fashioncs.engine.runner import TurnRunner
from fashioncs.ingress.worker import Worker, WorkerLimits
from fashioncs.llm.anthropic_client import AnthropicLLM
from fashioncs.llm.budget import BudgetLimits
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import LLMClient, Tier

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
