"""The real ``lookup_policy`` and ``search_products`` ports over the hybrid index.

Both pass the shared contract suites in ``tests/contracts``, like the fakes.

- Policy: clauses come from the published build but are returned from the
  snapshot in force on ``as_of`` (text rendered with that revision's params); a
  build whose knowledge hash differs from the running knowledge is stale and the
  call fails closed (``UNAVAILABLE``), never answering from an old policy.
- Products: a known style code in the query skips semantic search and goes to SQL;
  otherwise hybrid retrieval with the filters applied in SQL first. Results carry
  style codes and names only. A stale catalog index only logs a warning.
"""

from __future__ import annotations

from typing import Any

import structlog

from fashioncs.data.dataset import vn_date
from fashioncs.knowledge.chunks import render_params
from fashioncs.knowledge.snapshot import PolicySnapshot, snapshot_at
from fashioncs.retrieval.encoder import EmbeddingCacheMiss
from fashioncs.retrieval.search import (
    IndexNotReady,
    Pin,
    ProductFilters,
    QueryTooLong,
    RetrievalResult,
    Retriever,
    read_pin,
)
from fashioncs.tools.base import ErrorCode, Ok, ToolContext, ToolError, ok
from fashioncs.tools.ports import (
    Decision,
    PolicyClause,
    PolicyQuery,
    PolicyResult,
    SearchCandidate,
    SearchInput,
    SearchResult,
)

log = structlog.get_logger(__name__)

STALE = "knowledge index is stale"
NOT_READY = "knowledge index is not available"


async def _retrieve(
    retriever: Retriever,
    ctx: ToolContext,
    pin: Pin,
    route: str,
    query: str,
    **kwargs: Any,
) -> RetrievalResult:
    """Retriever failures as typed tool errors, so callers see ``UNAVAILABLE``."""
    try:
        async with ctx.sessions() as session:
            return await retriever.retrieve(session, pin, route, query, **kwargs)
    except (IndexNotReady, EmbeddingCacheMiss) as exc:
        raise ToolError(ErrorCode.UNAVAILABLE, NOT_READY) from exc
    except QueryTooLong as exc:
        raise ToolError(ErrorCode.INVALID_INPUT, "query is too long") from exc


async def _pin(ctx: ToolContext, fixed: Pin | None) -> Pin:
    if fixed is not None:
        return fixed
    try:
        async with ctx.sessions() as session:
            return await read_pin(session)
    except IndexNotReady as exc:
        raise ToolError(ErrorCode.UNAVAILABLE, NOT_READY) from exc


class IndexedPolicyLookup:
    def __init__(
        self, retriever: Retriever, knowledge_hash: str, pin: Pin | None = None
    ) -> None:
        self.retriever = retriever
        self.knowledge_hash = knowledge_hash
        self.pin = pin

    async def lookup(self, inp: PolicyQuery, ctx: ToolContext) -> Ok[PolicyResult]:
        day = inp.as_of or ctx.policy.as_of
        try:
            snapshot = (
                ctx.policy.snapshot
                if day == ctx.policy.as_of
                else snapshot_at(ctx.knowledge, day)
            )
        except LookupError as exc:
            raise ToolError(
                ErrorCode.INVALID_INPUT, "no policy is in force on that date"
            ) from exc
        pin = await _pin(ctx, self.pin)
        if pin.knowledge_hash != self.knowledge_hash:
            raise ToolError(ErrorCode.UNAVAILABLE, STALE)
        result = await _retrieve(
            self.retriever,
            ctx,
            pin,
            "policy",
            inp.query,
            as_of=day,
            topic=inp.topic,
            normalized_query=inp.restored_query,
        )
        clauses = tuple(
            _from_snapshot(snapshot, c.clause_id, c.revision) for c in result.clauses
        )
        data = PolicyResult(
            snapshot_id=snapshot.snapshot_id,
            as_of=day,
            clauses=clauses,
            decision=result.decision,
        )
        return ok(data, ctx, f"index:{pin.build_id}:policy:{snapshot.snapshot_id}")


def _from_snapshot(
    snapshot: PolicySnapshot, clause_id: str, revision: int | None
) -> PolicyClause:
    found = snapshot.clause(clause_id)
    if found is None or found[0].revision != revision:
        # The index and the snapshot disagree: never mix two policy versions.
        raise ToolError(ErrorCode.UNAVAILABLE, STALE)
    rev, clause = found
    return PolicyClause(
        clause_id=clause.clause_id,
        doc_id=rev.doc_id,
        revision=rev.revision,
        title=clause.title,
        text=render_params(clause.text, rev.params),
        depends_on=clause.depends_on,
    )


class IndexedProductSearch:
    def __init__(
        self, retriever: Retriever, catalog_hash: str, pin: Pin | None = None
    ) -> None:
        self.retriever = retriever
        self.catalog_hash = catalog_hash
        self.pin = pin

    async def search(self, inp: SearchInput, ctx: ToolContext) -> Ok[SearchResult]:
        pin = await _pin(ctx, self.pin)
        if pin.catalog_hash != self.catalog_hash:
            log.warning("product_index_stale", build_id=pin.build_id)
        f = inp.filters
        filters = ProductFilters(
            at=ctx.now(),
            category=f.category,
            gender=f.gender,
            color=f.color,
            size=f.size,
            max_price=f.max_price,
            occasion=f.occasion,
        )
        today = vn_date(ctx.now())
        codes = self.retriever.prepare(inp.query).constraints.style_codes
        if codes:
            # Its own session: the connection is back in the pool before the
            # (CPU-bound) query embedding of the hybrid path below.
            async with ctx.sessions() as session:
                named = await self.retriever.exact_products(
                    session, pin, today, codes, filters
                )
            if named:
                candidates = tuple(
                    SearchCandidate(
                        style_code=code, name=name, score=1.0, match_reason="code"
                    )
                    for code, name in named[: inp.limit]
                )
                data = SearchResult(candidates=candidates, decision=Decision.ANSWER)
                return ok(data, ctx, f"index:{pin.build_id}:product:code")
        result = await _retrieve(
            self.retriever,
            ctx,
            pin,
            "product",
            inp.query,
            as_of=today,
            filters=filters,
            limit=inp.limit,
            normalized_query=inp.restored_query,
        )
        candidates = tuple(
            SearchCandidate(
                style_code=c.clause_id,
                name=c.title,
                score=c.score,
                match_reason="hybrid",
            )
            for c in result.clauses[: inp.limit]
        )
        data = SearchResult(candidates=candidates, decision=result.decision)
        return ok(data, ctx, f"index:{pin.build_id}:product")
