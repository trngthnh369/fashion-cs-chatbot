"""The real ports, for ``fashioncs run`` only (Phase 6).

``build_llm`` makes the process's single ``FallbackLLM`` from ``Settings``
(its breaker thresholds through ``from_settings``). The candidates come from the
same settings as ``BudgetLimits.models``, so the reservation always prices the
models that can actually serve a tier; the check fails loudly if they ever
disagree.

``production_ports`` builds the indexed retrieval ports and refuses to start
when the live encoder or the published index is missing or stale;
``build_http_graph`` is the Send API client.

Split from ``runtime`` so that what runs on fakes (the offline demo, the tests)
never imports the model SDK, the encoder runtime or our Graph client: importing
the SDK alone took 3.8 s of the demo's start in one import profile.
Nothing here makes a request: the Anthropic client and the Graph client open no
connection until a call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import httpx2
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.channels.graph_http import HttpGraph
from fashioncs.config import Settings
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.llm.anthropic_client import AnthropicLLM
from fashioncs.llm.budget import BudgetLimits
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import LLMClient, Tier
from fashioncs.retrieval.adapters import IndexedPolicyLookup, IndexedProductSearch
from fashioncs.retrieval.generations import generation_1
from fashioncs.retrieval.indexer import load_style_facts, plan_build
from fashioncs.retrieval.ops import make_encoder
from fashioncs.retrieval.search import IndexNotReady, Retriever, read_pin
from fashioncs.tools.ports import PolicyLookup, ProductSearch

ANTHROPIC = "anthropic"
# A probe query: the encoder must load and embed before anything is served.
ENCODER_PROBE = "áo khoác"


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
