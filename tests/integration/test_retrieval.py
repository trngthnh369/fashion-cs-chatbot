"""The real retrieval ports and the indexer against Postgres (Phase 3).

The index is built with the committed embedding cache, so these tests are keyless:
the shared contract suites (the gate Phase 4 waits on), index idempotency and
revisions, a build killed before its commit, pinned reads across a cutover, the
live catalog filters and stale-index handling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine

from contracts.policy_lookup import PolicyLookupContract
from contracts.product_search import ProductSearchContract
from fashioncs.data.dataset import Dataset
from fashioncs.db.engine import create_session_factory
from fashioncs.db.models import (
    INDEX_TABLES,
    IndexBuild,
    IndexBuildMember,
    IndexPointer,
    KbChunk,
    Style,
)
from fashioncs.eval.cache import cache_dir
from fashioncs.eval.context import load_context
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.retrieval import indexer, ops
from fashioncs.retrieval.adapters import IndexedPolicyLookup, IndexedProductSearch
from fashioncs.retrieval.catalog_docs import style_facts
from fashioncs.retrieval.encoder import (
    CachedEncoder,
    EmbeddingCacheMiss,
    Kind,
    Vectors,
)
from fashioncs.retrieval.generations import Generation, generation_1
from fashioncs.retrieval.indexer import build_index, plan_build
from fashioncs.retrieval.search import DENSE_K, Retriever, _dense_order, read_pin
from fashioncs.tools.base import Err, ErrorCode, Ok, ToolContext
from fashioncs.tools.ports import (
    Decision,
    PolicyQuery,
    ProductSearch,
    SearchInput,
    lookup_policy,
    search_products,
)
from tool_support import ContextFactory

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
TEENCODE = ROOT / "knowledge" / "teencode.yaml"
INDEX_TIME = datetime(2026, 11, 20, 1, tzinfo=UTC)


@pytest.fixture(scope="session")
def generation() -> Generation:
    return generation_1()


@pytest.fixture(scope="session")
def encoder(generation: Generation) -> CachedEncoder:
    return CachedEncoder(generation.spec, cache_dir(generation, ROOT))


@pytest.fixture(scope="session")
def retriever(
    generation: Generation, encoder: CachedEncoder, dataset: Dataset
) -> Retriever:
    codes = frozenset(s["style_code"] for s in dataset.tables["styles"])
    return Retriever(generation, encoder, load_teencode(TEENCODE), codes)


def _plan(knowledge: KnowledgeBase, dataset: Dataset, generation: Generation) -> Any:
    tables = dataset.tables
    facts = style_facts(tables["styles"], tables["categories"], tables["variants"])
    return plan_build(knowledge, facts, generation, TEENCODE)


@pytest.fixture
async def indexed_engine(
    seeded_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: CachedEncoder,
) -> AsyncEngine:
    """A fresh published index of the shipped knowledge and catalog.

    The index tables are emptied first: builds are content-addressed, so rows a
    previous test left behind would let a re-index skip the work it is tested on.
    """
    async with seeded_engine.begin() as conn:
        # Constant table names, never user input.
        # embedding_generations stays: its rows come from the migrations.
        index = [t for t in INDEX_TABLES if t != "embedding_generations"]
        await conn.execute(text(f"TRUNCATE {', '.join(index)}"))
    sessions = create_session_factory(seeded_engine)
    await build_index(sessions, knowledge, generation, encoder, TEENCODE, INDEX_TIME)
    return seeded_engine


@pytest.fixture
def indexed_ctx(
    indexed_engine: AsyncEngine,
    make_ctx: ContextFactory,
    retriever: Retriever,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    generation: Generation,
) -> ToolContext:
    plan = _plan(knowledge, dataset, generation)
    return replace(
        make_ctx(),
        policy_lookup=IndexedPolicyLookup(retriever, plan.knowledge_hash),
        product_search=IndexedProductSearch(retriever, plan.catalog_hash),
    )


class TestIndexedPolicyLookup(PolicyLookupContract):
    @pytest.fixture
    def policy_ctx(self, indexed_ctx: ToolContext) -> ToolContext:
        return indexed_ctx


class TestIndexedProductSearch(ProductSearchContract):
    @pytest.fixture
    def search_ctx(self, indexed_ctx: ToolContext) -> ToolContext:
        return indexed_ctx

    @pytest.fixture
    def search_impl(self, indexed_ctx: ToolContext) -> ProductSearch:
        return indexed_ctx.product_search

    @pytest.fixture
    def catalog(self, dataset: Dataset) -> Dataset:
        return dataset


# --- indexer -----------------------------------------------------------------------


async def _count(engine: AsyncEngine, column: Any) -> int:
    async with engine.connect() as conn:
        return int(await conn.scalar(select(func.count(column))) or 0)


async def test_a_reindex_with_no_change_writes_nothing(
    indexed_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: CachedEncoder,
) -> None:
    chunks = await _count(indexed_engine, KbChunk.content_hash)
    builds = await _count(indexed_engine, IndexBuild.build_id)

    outcome = await build_index(
        create_session_factory(indexed_engine),
        knowledge,
        generation,
        encoder,
        TEENCODE,
        INDEX_TIME,
    )

    assert not outcome.created
    assert await _count(indexed_engine, KbChunk.content_hash) == chunks
    assert await _count(indexed_engine, IndexBuild.build_id) == builds


class CacheOrSeeded:
    """The committed cache, plus a seeded vector for a text it lacks.

    The revision fixtures write text the shipped knowledge never had; these tests
    check index mechanics (revisions, pins, cutover), not semantic quality, so a
    deterministic stand-in vector keeps them keyless.
    """

    def __init__(self, cached: CachedEncoder) -> None:
        self.cached = cached
        self.spec = cached.spec

    def encode(self, texts: Sequence[str], kind: Kind) -> Vectors:
        rows = []
        for t in texts:
            try:
                rows.append(self.cached.encode([t], kind)[0])
            except EmbeddingCacheMiss:
                seed = int.from_bytes(t.encode("utf-8")[:8].ljust(8, b"0"), "big")
                v = np.random.default_rng(seed + len(t)).standard_normal(self.spec.dim)
                rows.append((v / np.linalg.norm(v)).astype(np.float32))
        return np.stack(rows) if rows else self.cached.encode([], kind)


def _with_new_shipping_revision(knowledge: KnowledgeBase) -> KnowledgeBase:
    """Shipping r2 from 2027-01-01 with a higher free-shipping threshold."""
    r1 = knowledge.revisions("shipping")[0]
    start = date(2027, 1, 1)
    params = {**r1.params, "free_shipping_threshold_vnd": 600_000}
    r2 = r1.model_copy(
        update={"revision": 2, "effective_from": start, "params": params}
    )
    closed = r1.model_copy(update={"effective_to": start})
    policies = (
        *tuple(p for p in knowledge.policies if p.doc_id != "shipping"),
        closed,
        r2,
    )
    return knowledge.model_copy(update={"policies": policies})


async def test_a_param_change_is_a_new_revision_beside_the_old_one(
    indexed_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    generation: Generation,
    encoder: CachedEncoder,
    retriever: Retriever,
) -> None:
    changed = _with_new_shipping_revision(knowledge)
    old = _plan(knowledge, dataset, generation)
    new = _plan(changed, dataset, generation)
    old_texts = {c.chunk_id: c.text_hash for c in old.chunks if c.doc_id == "shipping"}

    class OnlyNewTexts:
        """Fails if anything but the new revision's changed text is embedded."""

        spec = encoder.spec

        def encode(self, texts: Sequence[str], kind: Kind) -> Vectors:
            assert all("600.000" in t for t in texts), texts
            return CacheOrSeeded(encoder).encode(texts, kind)

    sessions = create_session_factory(indexed_engine)
    try:
        outcome = await build_index(
            sessions, changed, generation, OnlyNewTexts(), TEENCODE, INDEX_TIME
        )
        new_texts = {
            c.chunk_id: c.text_hash for c in new.chunks if c.doc_id == "shipping"
        }

        assert outcome.created
        assert {k: new_texts[k] for k in old_texts} == old_texts  # r1 text unchanged
        assert any(k.endswith("@r2") for k in new_texts)
        async with sessions() as session:
            pin = await read_pin(session)
            before = await retriever.retrieve(
                session, pin, "policy", "miễn phí giao hàng", date(2026, 12, 31)
            )
            after = await retriever.retrieve(
                session, pin, "policy", "miễn phí giao hàng", date(2027, 1, 2)
            )
        assert {c.revision for c in before.clauses if c.doc_id == "shipping"} == {1}
        assert {c.revision for c in after.clauses if c.doc_id == "shipping"} == {2}
    finally:
        # Back to the shipped knowledge for the other tests.
        await build_index(
            sessions, knowledge, generation, encoder, TEENCODE, INDEX_TIME
        )


async def _index_state(engine: AsyncEngine) -> tuple[Any, ...]:
    async with engine.connect() as conn:
        pointer = await conn.scalar(select(IndexPointer.build_id))
    return (
        pointer,
        await _count(engine, KbChunk.content_hash),
        await _count(engine, IndexBuild.build_id),
        await _count(engine, IndexBuildMember.content_hash),
        await _count_vectors(engine),
    )


async def _count_vectors(engine: AsyncEngine) -> int:
    async with engine.connect() as conn:
        count = await conn.scalar(text("SELECT count(*) FROM kb_vectors_g1"))
    return int(count or 0)


async def test_an_encoder_failure_writes_nothing(
    indexed_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: CachedEncoder,
) -> None:
    before = await _index_state(indexed_engine)

    class Dies:
        spec = encoder.spec

        def encode(self, texts: Sequence[str], kind: Kind) -> Vectors:
            raise RuntimeError("killed")

    with pytest.raises(RuntimeError, match="killed"):
        await build_index(
            create_session_factory(indexed_engine),
            _with_new_shipping_revision(knowledge),
            generation,
            Dies(),
            TEENCODE,
            INDEX_TIME,
        )

    assert await _index_state(indexed_engine) == before


async def test_a_build_killed_inside_its_transaction_leaves_the_old_build_live(
    indexed_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: CachedEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = await _index_state(indexed_engine)

    async def dies(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("killed at publish")

    # Chunks, vectors and members are already written in the transaction.
    monkeypatch.setattr(indexer, "publish_build", dies)
    with pytest.raises(RuntimeError, match="killed at publish"):
        await build_index(
            create_session_factory(indexed_engine),
            _with_new_shipping_revision(knowledge),
            generation,
            CacheOrSeeded(encoder),
            TEENCODE,
            INDEX_TIME,
        )

    assert await _index_state(indexed_engine) == before


@pytest.mark.parametrize("gate_passes", [True, False])
async def test_a_reverted_build_goes_through_the_gate_again(
    indexed_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: CachedEncoder,
    monkeypatch: pytest.MonkeyPatch,
    gate_passes: bool,
) -> None:
    sessions = create_session_factory(indexed_engine)
    async with sessions() as session:
        shipped = (await read_pin(session)).build_id
    await build_index(
        sessions,
        _with_new_shipping_revision(knowledge),
        generation,
        CacheOrSeeded(encoder),
        TEENCODE,
        INDEX_TIME,
    )
    async with sessions() as session:
        changed = (await read_pin(session)).build_id

    async def fake_gate(*args: Any) -> tuple[dict[str, Any], list[str], list[str]]:
        return {}, [] if gate_passes else ["accented.kb_recall5"], []

    monkeypatch.setattr(ops, "_gate", fake_gate)
    try:
        # The knowledge goes back to the shipped files: the retired build again.
        outcome, failures = await ops.run_index(
            indexed_engine,
            load_context(ROOT),
            ROOT,
            "cache",
            skip_gate=False,
            skip_reason=None,
            app_mode="test",
        )

        assert outcome.build_id == shipped
        assert outcome.published is gate_passes
        assert bool(failures) is not gate_passes
        async with sessions() as session:
            live = (await read_pin(session)).build_id
        assert live == (shipped if gate_passes else changed)
    finally:
        await build_index(
            sessions, knowledge, generation, encoder, TEENCODE, INDEX_TIME
        )


async def test_a_pinned_read_keeps_its_build_across_a_cutover(
    indexed_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    generation: Generation,
    encoder: CachedEncoder,
    retriever: Retriever,
) -> None:
    sessions = create_session_factory(indexed_engine)
    async with sessions() as session:
        pinned = await read_pin(session)
    try:
        await build_index(
            sessions,
            _with_new_shipping_revision(knowledge),
            generation,
            CacheOrSeeded(encoder),
            TEENCODE,
            INDEX_TIME,
        )
        async with sessions() as session:
            current = await read_pin(session)
            result = await retriever.retrieve(
                session, pinned, "policy", "miễn phí giao hàng", date(2027, 1, 2)
            )
        assert current.build_id != pinned.build_id
        assert result.build_id == pinned.build_id
        # The old build has no r2: the pinned turn never sees the new revision.
        assert {c.revision for c in result.clauses if c.doc_id == "shipping"} <= {1}
    finally:
        await build_index(
            sessions, knowledge, generation, encoder, TEENCODE, INDEX_TIME
        )


# --- ports -------------------------------------------------------------------------


async def test_a_style_made_inactive_drops_out_at_once(
    indexed_ctx: ToolContext, indexed_engine: AsyncEngine, dataset: Dataset
) -> None:
    style = next(s for s in dataset.tables["styles"] if s["active"])
    query = SearchInput(query=style["name"], limit=10)
    first = await search_products(query, indexed_ctx)
    try:
        async with indexed_engine.begin() as conn:
            await conn.execute(
                update(Style)
                .where(Style.style_code == style["style_code"])
                .values(active=False)
            )
        later = await search_products(query, indexed_ctx)
    finally:
        async with indexed_engine.begin() as conn:
            await conn.execute(
                update(Style)
                .where(Style.style_code == style["style_code"])
                .values(active=True)
            )

    assert isinstance(first, Ok)
    assert isinstance(later, Ok)
    assert style["style_code"] in {c.style_code for c in first.data.candidates}
    assert style["style_code"] not in {c.style_code for c in later.data.candidates}


async def test_a_known_style_code_skips_semantic_search(
    indexed_ctx: ToolContext,
) -> None:
    result = await search_products(
        SearchInput(query="áo SM001 còn không shop"), indexed_ctx
    )

    assert isinstance(result, Ok)
    assert [(c.style_code, c.match_reason) for c in result.data.candidates] == [
        ("SM001", "code")
    ]


async def test_a_stale_knowledge_index_fails_policy_answers_closed(
    indexed_ctx: ToolContext, retriever: Retriever
) -> None:
    stale = replace(indexed_ctx, policy_lookup=IndexedPolicyLookup(retriever, "0" * 64))

    result = await lookup_policy(PolicyQuery(query="giao hàng"), stale)

    assert isinstance(result, Err)
    assert (result.code, result.message) == (
        ErrorCode.UNAVAILABLE,
        "knowledge index is stale",
    )


async def test_no_published_index_is_unavailable(
    indexed_ctx: ToolContext, indexed_engine: AsyncEngine
) -> None:
    async with indexed_engine.begin() as conn:
        saved = (
            (await conn.execute(text("SELECT * FROM index_pointer"))).mappings().all()
        )
        await conn.execute(text("DELETE FROM index_pointer"))
    try:
        result = await lookup_policy(PolicyQuery(query="giao hàng"), indexed_ctx)
    finally:
        async with indexed_engine.begin() as conn:
            for row in saved:
                await conn.execute(
                    text(
                        "INSERT INTO index_pointer VALUES "
                        "(:pointer_id, :build_id, :generation_id, :switched_at)"
                    ),
                    dict(row),
                )

    assert isinstance(result, Err)
    assert result.code is ErrorCode.UNAVAILABLE


async def test_a_retriever_failure_is_a_typed_unavailable(
    indexed_ctx: ToolContext,
) -> None:
    # Not in the committed cache: the cache encoder refuses it.
    result = await lookup_policy(
        PolicyQuery(query="câu này không có trong cache"), indexed_ctx
    )

    assert isinstance(result, Err)
    assert result.code is ErrorCode.UNAVAILABLE


async def test_the_runtime_path_embeds_the_normalized_query(
    indexed_engine: AsyncEngine, retriever: Retriever
) -> None:
    sessions = create_session_factory(indexed_engine)
    async with sessions() as session:
        pin = await read_pin(session)
        # The raw text is not in the cache; only the normalized query is embedded.
        result = await retriever.retrieve(
            session,
            pin,
            "policy",
            "mien phi ship ko vay",
            date(2026, 11, 20),
            normalized_query="miễn phí giao hàng",
        )

    assert result.decision is not Decision.ABSTAIN
    assert any(c.doc_id == "shipping" for c in result.clauses)


async def test_clause_expansion_follows_depends_on_transitively(
    indexed_engine: AsyncEngine, retriever: Retriever
) -> None:
    sessions = create_session_factory(indexed_engine)
    async with sessions() as session:
        pin = await read_pin(session)
        result = await retriever.retrieve(
            session, pin, "policy", "thời hạn trả hàng", date(2026, 11, 20)
        )

    found = {c.clause_id: c for c in result.clauses}
    assert "RET-2.1" in found  # RET-2.1 -> RET-2.4 -> RET-2.3 and EXC-1.5
    assert {"RET-2.4", "RET-2.3", "EXC-1.5"} <= set(found)
    for clause in result.clauses:
        assert set(clause.depends_on) <= set(found), clause.clause_id


async def test_the_runtime_path_judges_the_normalized_query(
    indexed_engine: AsyncEngine, retriever: Retriever
) -> None:
    sessions = create_session_factory(indexed_engine)
    async with sessions() as session:
        pin = await read_pin(session)
        # Not one raw word is in the corpus; the normalized query carries them.
        result = await retriever.retrieve(
            session,
            pin,
            "policy",
            "is delivery free of charge",
            date(2026, 11, 20),
            normalized_query="miễn phí giao hàng",
        )

    assert result.signals.coverage > 0
    assert result.decision is not Decision.ABSTAIN


async def test_the_accented_dense_order_carries_the_build_hub_penalty(
    indexed_engine: AsyncEngine,
    generation: Generation,
    encoder: CachedEncoder,
    retriever: Retriever,
) -> None:
    # The study's hub scores (eval/reports/accented-ranking-2026-11-22.md): every
    # non-product chunk of the build, its accented vector, FAQ-009 the strongest
    # hub. generation 1 ships the weight at 0, so the study weight is set here.
    weight = 0.155
    penalized = Retriever(
        replace(generation, dense_hub={"policy_faq:accented": weight}),
        encoder,
        retriever.teencode,
        retriever.known_codes,
    )
    sessions = create_session_factory(indexed_engine)
    async with sessions() as session:
        pin = await read_pin(session)
        hubs = await penalized._hub_scores(session, pin)
        chunk_of = dict(
            (
                await session.execute(
                    text(
                        "SELECT c.content_hash, c.chunk_id FROM kb_chunks c "
                        "JOIN index_build_members m ON m.content_hash = c.content_hash "
                        "WHERE m.build_id = :b AND c.doc_type <> 'product'"
                    ),
                    {"b": pin.build_id},
                )
            ).all()
        )
        rows, lists, _ = await penalized.candidates(
            session, pin, "policy_faq", "thời hạn trả hàng", date(2026, 11, 20)
        )

    assert set(hubs) == set(chunk_of)
    assert chunk_of[max(hubs, key=hubs.__getitem__)].startswith("FAQ-009")
    assert penalized._hubs[pin.build_id] is hubs  # computed once per build
    assert lists.dense == tuple(_dense_order(rows, hubs, weight, DENSE_K))
