"""Hybrid retrieval over one published index build (Phase 3, section 3.4).

One SQL round trip scores every candidate row of the pinned build, after the
filters (route doc types, effective range on the Vietnam-local ``as_of``, topic,
live catalog filters for products):

- lexical: ``ts_rank_cd`` on the stored ``tsv`` for the raw-normalized tokens and,
  when the understanding step supplies one, the normalized query;
- fuzzy: ``word_similarity`` on folded titles (typos, partial names);
- dense: exact cosine against the generation's vector table.

Python keeps the top of each list, fuses them with Reciprocal Rank Fusion for
ordering only, expands a hit to its full clause plus the ``depends_on`` closure,
and decides ``answer | clarify | abstain`` on calibrated signals (never on RRF).
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.catalog import paid_floors
from fashioncs.knowledge.normalize import (
    STOPWORDS,
    QueryText,
    Teencode,
    foreign_share,
    has_accents,
    lexical_terms,
    prepare_query,
)
from fashioncs.retrieval.encoder import Encoder
from fashioncs.retrieval.generations import Fusion, Generation, Thresholds
from fashioncs.tools.ports import Decision

RRF_K = 60
LEXICAL_K = 20
FUZZY_K = 10
DENSE_K = 20
TOP_CLAUSES = 8
FUZZY_MIN = 0.3
_VECTOR_TABLE = re.compile(r"kb_vectors_g\d+")
# The ports cap queries at 300 characters; this guards callers that bypass them
# (the Phase 4 normalized query comes from a model). Longer text is a caller bug.
MAX_QUERY_CHARS = 300
# Concurrent encoder calls: ONNX already uses several threads per call, and a
# timed-out await does not stop its worker thread, so unbounded calls pile up.
ENCODE_CONCURRENCY = 2


class QueryTooLong(ValueError):
    """A query longer than ``MAX_QUERY_CHARS`` reached the retriever."""


def _check_length(query: str) -> str:
    if len(query) > MAX_QUERY_CHARS:
        raise QueryTooLong(f"query of {len(query)} chars (max {MAX_QUERY_CHARS})")
    return query


ROUTES: dict[str, tuple[str, ...]] = {
    "policy": ("policy",),
    "policy_faq": ("policy", "faq", "size_guide", "care_guide"),
    "product": ("product",),
}


class IndexNotReady(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Pin:
    """The build and generation a turn reads from start to end."""

    build_id: str
    generation_id: int
    knowledge_hash: str
    catalog_hash: str


@dataclass(frozen=True, slots=True)
class ProductFilters:
    at: datetime  # prices are read at this instant
    category: str | None = None
    gender: str | None = None
    color: str | None = None
    size: str | None = None
    # Compared with the sale price (promotions applied, no loyalty tier): one
    # definition for every caller; get_price quotes a member's own tier price.
    max_price: int | None = None
    occasion: str | None = None


@dataclass(frozen=True, slots=True)
class Signals:
    dense_top: float
    lexical_ratio: float
    fuzzy_top: float
    # Share of the query's content tokens found in any candidate of the route;
    # 1.0 when the query has no content token. Zero means not one shared word.
    coverage: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return {
            "dense_top": round(self.dense_top, 4),
            "lexical_ratio": round(self.lexical_ratio, 4),
            "fuzzy_top": round(self.fuzzy_top, 4),
            "coverage": round(self.coverage, 4),
        }


@dataclass(frozen=True, slots=True)
class Row:
    content_hash: str
    chunk_id: str
    clause_id: str
    doc_id: str
    revision: int | None
    doc_type: str
    title: str
    text: str
    depends_on: tuple[str, ...]
    part: int
    lexical: float
    lexical_match: bool
    lexical_norm: float
    lexical_norm_match: bool
    fuzzy: float
    cosine: float
    folded_tokens: frozenset[str]

    @property
    def key(self) -> tuple[str, str, int | None]:
        return (self.doc_id, self.clause_id, self.revision)


@dataclass(frozen=True, slots=True)
class RetrievedClause:
    clause_id: str
    doc_id: str
    revision: int | None
    doc_type: str
    title: str
    text: str
    chunk_ids: tuple[str, ...]
    depends_on: tuple[str, ...]
    # Position in the fused order mapped to (0, 1], 1.0 for the top clause:
    # ordering only, not a relevance probability; 0.0 for depends_on additions.
    score: float
    via: str  # "ranked" or "depends_on"


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    route: str
    as_of: date
    build_id: str
    generation_id: int
    clauses: tuple[RetrievedClause, ...]
    decision: Decision
    signals: Signals
    latency_ms: float


def _cosine(accented: float | None, plain: float | None, unaccented: bool) -> float:
    """An unaccented query takes the better of the two doc forms per row.

    Unaccented Vietnamese is closer to the unaccented docs; English and other
    unaccented text is closer to the accented ones.
    """
    if accented is None:
        return 0.0
    if unaccented and plain is not None:
        return max(float(accented), float(plain))
    return float(accented)


# Unaccented text with at least this share of non-Vietnamese words is English.
# Dev and test: 98.8% of English variants, 0.3% of no-accent variants.
FOREIGN_SHARE_MIN = 0.34


def query_mode(query: str, neutral: frozenset[str] = frozenset()) -> str:
    """``accented``, ``unaccented`` (Vietnamese typed without accents) or ``english``.

    Each mode has its own fusion weights, so tuning for unaccented Vietnamese can
    never take English along with it (they share the absence of accents only).
    """
    if has_accents(query):
        return "accented"
    if foreign_share(query, neutral) >= FOREIGN_SHARE_MIN:
        return "english"
    return "unaccented"


def decide(signals: Signals, thresholds: Thresholds) -> Decision:
    if signals.coverage == 0 and signals.dense_top < thresholds.dense_answer:
        # Not one content word shared with the corpus and no strong semantic match:
        # gibberish or another domain. On dev, zero-coverage Vietnamese queries are
        # almost all off-topic; so clarify needs at least one shared word, and raw
        # English without a strong match abstains (Phase 4 translates it first).
        return Decision.ABSTAIN
    if signals.dense_top >= thresholds.dense_answer or (
        signals.lexical_ratio >= thresholds.lexical_answer
        and signals.dense_top >= thresholds.dense_floor
    ):
        return Decision.ANSWER
    if (
        signals.dense_top >= thresholds.dense_clarify
        or signals.lexical_ratio >= thresholds.lexical_clarify
    ):
        return Decision.CLARIFY
    return Decision.ABSTAIN


def content_tokens(folded: Sequence[str]) -> list[str]:
    """Distinct tokens that carry meaning (function words and digits removed)."""
    return list(
        dict.fromkeys(t for t in folded if t not in STOPWORDS and not t.isdigit())
    )


def tsquery(folded: Sequence[str]) -> str | None:
    """An OR query over content syllables and bigrams.

    Folded tokens are ``[0-9a-z]+``, so the terms need no escaping.
    """
    words = content_tokens(folded)
    terms = list(dict.fromkeys(words + lexical_terms(list(folded))[len(folded) :]))
    return " | ".join(terms) if terms else None


def vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.7g}" for v in values) + "]"


def rrf(
    lists: Sequence[Sequence[Any]], weights: Sequence[float] | None = None
) -> dict[Any, float]:
    """``score = sum w / (RRF_K + rank)`` over the lists a clause appears in."""
    scores: dict[Any, float] = {}
    for index, ranked in enumerate(lists):
        weight = 1.0 if weights is None else weights[index]
        if weight == 0:
            continue
        for rank, key in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (RRF_K + rank)
    return scores


def fused_order(lists: RankLists, fusion: Fusion, limit: int) -> list[Any]:
    scores = rrf(
        [lists.dense, lists.lexical, lists.lexical_norm, lists.fuzzy],
        [fusion.dense, fusion.lexical, fusion.lexical, fusion.fuzzy],
    )
    return sorted(scores, key=lambda k: (-scores[k], k[1]))[:limit]


class Reranker(Protocol):
    """A cross-encoder: one relevance logit per document, higher ranks first."""

    def score(self, query: str, docs: Sequence[str]) -> Iterable[float]: ...


# The only route the bake-off measured a reranker on (phase-03-rag.md, 2026-11-21).
RERANK_ROUTE = "policy_faq"


def rerank_top(
    reranker: Reranker, query: str, rows: Sequence[Row], ranked: Sequence[Any]
) -> list[Any]:
    """The fused keys re-ordered by the best logit over each clause's chunks.

    The bake-off's ``top8`` arm: the query as the dense channel embeds it against
    the stored (accented) chunk text, the pool is the fused list itself, ties break
    on the clause id (the bake-off broke them on the canonical id). Nothing outside
    the pool can enter.
    """
    pool = set(ranked)
    parts = [r for r in rows if r.key in pool]
    if not parts:
        return list(ranked)
    logits = reranker.score(query, [r.text for r in parts])
    best: dict[Any, float] = {}
    for row, logit in zip(parts, logits, strict=True):
        best[row.key] = max(best.get(row.key, float("-inf")), float(logit))
    return sorted(ranked, key=lambda k: (-best.get(k, float("-inf")), k[1]))


@dataclass(frozen=True, slots=True)
class RankLists:
    """Clause keys ranked by each retriever, before fusion."""

    dense: tuple[Any, ...]
    lexical: tuple[Any, ...]
    lexical_norm: tuple[Any, ...]
    fuzzy: tuple[Any, ...]


def rank_lists(
    rows: Sequence[Row],
    with_normalized: bool,
    hubs: Mapping[str, float] | None = None,
    hub_weight: float = 0.0,
) -> RankLists:
    lexical = [r for r in rows if r.lexical_match]
    norm = [r for r in rows if r.lexical_norm_match] if with_normalized else []
    fuzzy = [r for r in rows if r.fuzzy >= FUZZY_MIN]
    dense = (
        _dense_order(rows, hubs, hub_weight, DENSE_K)
        if hubs is not None and hub_weight
        else _clause_order(rows, "cosine", DENSE_K)
    )
    return RankLists(
        dense=tuple(dense),
        lexical=tuple(_clause_order(lexical, "lexical", LEXICAL_K)),
        lexical_norm=tuple(_clause_order(norm, "lexical_norm", LEXICAL_K)),
        fuzzy=tuple(_clause_order(fuzzy, "fuzzy", FUZZY_K)),
    )


def _dense_order(
    rows: Sequence[Row], hubs: Mapping[str, float], weight: float, limit: int
) -> list[Any]:
    """Clause keys by cosine minus ``weight`` x the chunk's hub score.

    A hub chunk (generic wording, close to every other chunk, such as a short FAQ
    entry phrased like a question) otherwise outranks the specific clause for many
    unrelated queries. Ordering only: the decision signals keep the raw cosine.
    """
    ordered = sorted(
        (r for r in rows if r.cosine is not None),
        key=lambda r: (
            -(r.cosine - weight * hubs.get(r.content_hash, 0.0)),
            r.chunk_id,
        ),
    )
    keys: list[Any] = []
    for row in ordered:
        if row.key not in keys:
            keys.append(row.key)
        if len(keys) == limit:
            break
    return keys


def hub_scores(content_hashes: Sequence[str], vectors: Any) -> dict[str, float]:
    """Each chunk's mean cosine to every other chunk of the set (``rank_lists``)."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if len(content_hashes) < 2:
        return dict.fromkeys(content_hashes, 0.0)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        # A NaN hub would silently scramble the dense order of every query.
        raise ValueError("hub_scores needs finite, non-zero embeddings")
    unit = matrix / norms
    sim = unit @ unit.T
    means = (sim.sum(axis=1) - np.diag(sim)) / (len(content_hashes) - 1)
    return {h: float(m) for h, m in zip(content_hashes, means, strict=True)}


def _clause_order(rows: Sequence[Row], value: str, limit: int) -> list[Any]:
    """Clause keys ranked by ``value`` (rows with no signal left out)."""
    ordered = sorted(
        (r for r in rows if getattr(r, value) is not None),
        key=lambda r: (-getattr(r, value), r.chunk_id),
    )
    keys: list[Any] = []
    for row in ordered:
        if row.key not in keys:
            keys.append(row.key)
        if len(keys) == limit:
            break
    return keys


# Accented text vectors of every non-product chunk in the build (all revisions).
_HUB_VECTORS = """
SELECT c.content_hash, v.embedding::text AS embedding
FROM kb_chunks c
JOIN index_build_members m ON m.content_hash = c.content_hash
JOIN {vector_table} v ON v.text_hash = c.text_hash
WHERE m.build_id = :build_id AND c.doc_type <> 'product'
ORDER BY c.content_hash
"""

_CANDIDATES = """
WITH cand AS (
    SELECT c.*
    FROM kb_chunks c
    JOIN index_build_members m ON m.content_hash = c.content_hash
    WHERE m.build_id = :build_id
      AND c.doc_type = ANY(CAST(:types AS text[]))
      AND (c.effective_from IS NULL OR (c.effective_from <= :as_of
           AND (c.effective_to IS NULL OR :as_of < c.effective_to)))
      AND (CAST(:topic AS text) IS NULL OR c.doc_id = :topic)
      AND (CAST(:clause_ids AS text[]) IS NULL
           OR c.clause_id = ANY(CAST(:clause_ids AS text[])))
      {product_filter}
)
SELECT cand.content_hash, cand.chunk_id, cand.clause_id, cand.doc_id, cand.revision,
       cand.doc_type, cand.title, cand.text, cand.text_folded, cand.depends_on,
       cand.part,
       COALESCE(ts_rank_cd(cand.tsv, to_tsquery('simple', :tsq_raw)), 0) AS lex,
       COALESCE(cand.tsv @@ to_tsquery('simple', :tsq_raw), false) AS lex_match,
       COALESCE(ts_rank_cd(cand.tsv, to_tsquery('simple', :tsq_norm)), 0) AS lexn,
       COALESCE(cand.tsv @@ to_tsquery('simple', :tsq_norm), false) AS lexn_match,
       word_similarity(:qfold, cand.title_folded) AS fuzzy,
       CASE WHEN CAST(:qvec AS text) IS NULL THEN NULL
            ELSE 1 - (v.embedding <=> CAST(:qvec AS vector)) END AS cosine,
       CASE WHEN CAST(:qvec AS text) IS NULL THEN NULL
            ELSE 1 - (vu.embedding <=> CAST(:qvec AS vector)) END AS cosine_u
FROM cand
JOIN {vector_table} v ON v.text_hash = cand.text_hash
JOIN {vector_table} vu ON vu.text_hash = cand.unaccented_hash
"""

_PRODUCT_FILTER = """
      AND EXISTS (
          SELECT 1 FROM styles s
          WHERE s.style_code = c.clause_id AND s.active
            AND (CAST(:category AS text) IS NULL OR s.category_code = :category)
            AND (CAST(:gender AS text) IS NULL OR s.gender IN (:gender, 'unisex'))
            AND (CAST(:occasion AS text) IS NULL OR :occasion = ANY(s.occasion_tags)))
      AND (CAST(:color AS text) IS NULL OR EXISTS (
          SELECT 1 FROM variants v
          WHERE v.style_code = c.clause_id AND v.color_code = :color))
      AND (CAST(:size AS text) IS NULL OR EXISTS (
          SELECT 1 FROM variants v WHERE v.style_code = c.clause_id AND v.size = :size))
      AND (CAST(:price_styles AS text[]) IS NULL
           OR c.clause_id = ANY(CAST(:price_styles AS text[])))
"""

_POINTER = """
SELECT p.build_id, p.generation_id, b.source_hash, b.catalog_hash
FROM index_pointer p JOIN index_builds b ON b.build_id = p.build_id
WHERE p.pointer_id = 1 AND b.status = 'published'
"""


async def read_pin(session: AsyncSession) -> Pin:
    row = (await session.execute(text(_POINTER))).first()
    if row is None:
        raise IndexNotReady("no published knowledge index; run `fashioncs index`")
    return Pin(row.build_id, row.generation_id, row.source_hash, row.catalog_hash)


async def _within_price(
    session: AsyncSession, filters: ProductFilters
) -> list[str] | None:
    """Styles whose lowest paid price (promotions applied) meets ``max_price``."""
    if filters.max_price is None:
        return None
    floors = await paid_floors(session, filters.at)
    return sorted(code for code, price in floors.items() if price <= filters.max_price)


class Retriever:
    def __init__(
        self,
        generation: Generation,
        encoder: Encoder,
        teencode: Teencode,
        known_codes: frozenset[str] = frozenset(),
        reranker: Reranker | None = None,
    ) -> None:
        if not _VECTOR_TABLE.fullmatch(generation.vector_table):
            raise ValueError(f"bad vector table {generation.vector_table!r}")
        if encoder.spec.fingerprint() != generation.spec.fingerprint():
            raise ValueError("encoder does not match the generation fingerprint")
        self.generation = generation
        self.encoder = encoder
        self.teencode = teencode
        self.known_codes = known_codes
        self.reranker = reranker  # None (the default): the fused order is served
        # A thread semaphore, not an asyncio one: it is taken inside the worker
        # thread, so it binds to no event loop and caps the threads themselves.
        self._encode_slots = threading.BoundedSemaphore(ENCODE_CONCURRENCY)
        self._hubs: dict[str, dict[str, float]] = {}  # by build id; a build is fixed

    def mode(self, query: str) -> str:
        return query_mode(query, frozenset(self.teencode.entries))

    def prepare(self, query: str) -> QueryText:
        return prepare_query(_check_length(query), self.teencode, self.known_codes)

    def _encode_query(self, text_: str) -> Any:
        with self._encode_slots:
            return self.encoder.encode([text_], "query")[0]

    async def retrieve(
        self,
        session: AsyncSession,
        pin: Pin,
        route: str,
        query: str,
        as_of: date,
        *,
        topic: str | None = None,
        filters: ProductFilters | None = None,
        normalized_query: str | None = None,
        limit: int = TOP_CLAUSES,
        thresholds: Thresholds | None = None,
        fusion: Fusion | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        rows, lists, judged = await self.candidates(
            session,
            pin,
            route,
            query,
            as_of,
            topic=topic,
            filters=filters,
            normalized_query=normalized_query,
        )
        mode = self.mode(normalized_query or query)
        signals = self.signals(rows, judged)
        decision = decide(signals, thresholds or self.generation.thresholds_for(route))
        if (
            normalized_query is not None
            and judged.constraints.negated != self.prepare(query).constraints.negated
        ):
            decision = min(decision, Decision.CLARIFY, key=_DECISION_ORDER.index)
        clauses: tuple[RetrievedClause, ...] = ()
        if decision is not Decision.ABSTAIN:
            weights = fusion or self.generation.fusion_for(route, mode)
            ranked = fused_order(lists, weights, limit)
            if self.reranker is not None and route == RERANK_ROUTE:
                # Ordering only: the decision above stays on calibrated signals.
                # The bake-off scored the cleaned, teencode-expanded raw query.
                ranked = await asyncio.to_thread(
                    rerank_top,
                    self.reranker,
                    self.prepare(query).embedding_input,
                    rows,
                    ranked,
                )
            clauses = await self._expand(session, pin, as_of, rows, ranked)
        return RetrievalResult(
            route=route,
            as_of=as_of,
            build_id=pin.build_id,
            generation_id=pin.generation_id,
            clauses=clauses,
            decision=decision,
            signals=signals,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    async def candidates(
        self,
        session: AsyncSession,
        pin: Pin,
        route: str,
        query: str,
        as_of: date,
        *,
        topic: str | None = None,
        filters: ProductFilters | None = None,
        normalized_query: str | None = None,
    ) -> tuple[list[Row], RankLists, QueryText]:
        """Scored candidate rows and the per-retriever rankings (no fusion yet).

        An unaccented query is compared with the unaccented doc vectors: both
        sides then live in the same space, where accented docs score poorly.
        """
        if pin.generation_id != self.generation.generation_id:
            raise IndexNotReady("the pinned build uses another embedding generation")
        prepared = self.prepare(query)
        # The runtime path embeds the normalized (accent-restored) query when the
        # understanding step supplied one; the raw query still feeds lexical search.
        embedded = self.prepare(normalized_query) if normalized_query else prepared
        vector = await asyncio.to_thread(self._encode_query, embedded.embedding_input)
        norm_tokens = list(embedded.folded_tokens) if normalized_query else []
        rows = await self._rows(
            session,
            pin,
            ROUTES[route],
            as_of,
            topic=topic,
            filters=filters if route == "product" else None,
            raw=prepared.folded_tokens,
            normalized=norm_tokens,
            vector=vector_literal(vector),
            unaccented=self.mode(embedded.raw) != "accented",
        )
        weight = self.generation.dense_hub_for(route, self.mode(embedded.raw))
        hubs = await self._hub_scores(session, pin) if weight else None
        # The decision signals judge the text that was embedded: a raw English
        # message with a Vietnamese normalized query shares words with the corpus.
        return rows, rank_lists(rows, bool(norm_tokens), hubs, weight), embedded

    async def _hub_scores(self, session: AsyncSession, pin: Pin) -> dict[str, float]:
        """Hub scores of the pinned build's non-product chunks, once per build.

        No lock: concurrent first queries of a build may each compute the same
        scores (about 70 vectors, deterministic), which is cheaper than an asyncio
        lock that would bind this retriever to one event loop.
        """
        hubs = self._hubs.get(pin.build_id)
        if hubs is None:
            sql = _HUB_VECTORS.format(vector_table=self.generation.vector_table)
            result = (
                await session.execute(text(sql), {"build_id": pin.build_id})
            ).all()
            vectors = [
                [float(x) for x in r.embedding.strip("[]").split(",")] for r in result
            ]
            hubs = hub_scores([r.content_hash for r in result], vectors)
            self._hubs[pin.build_id] = hubs
        return hubs

    async def exact_products(
        self,
        session: AsyncSession,
        pin: Pin,
        as_of: date,
        codes: Sequence[str],
        filters: ProductFilters,
    ) -> list[tuple[str, str]]:
        """``(style_code, name)`` for named codes that are active and pass filters."""
        rows = await self._rows(
            session, pin, ("product",), as_of, filters=filters, clause_ids=codes
        )
        names = {r.clause_id: r.title for r in rows}
        return [(code, names[code]) for code in codes if code in names]

    async def _rows(
        self,
        session: AsyncSession,
        pin: Pin,
        types: Sequence[str],
        as_of: date,
        *,
        topic: str | None = None,
        filters: ProductFilters | None = None,
        raw: Sequence[str] = (),
        normalized: Sequence[str] = (),
        vector: str | None = None,
        clause_ids: Sequence[str] | None = None,
        unaccented: bool = False,
    ) -> list[Row]:
        sql = _CANDIDATES.format(
            product_filter=_PRODUCT_FILTER if filters is not None else "",
            vector_table=self.generation.vector_table,
        )
        params: dict[str, Any] = {
            "build_id": pin.build_id,
            "types": list(types),
            "as_of": as_of,
            "topic": topic,
            "clause_ids": list(clause_ids) if clause_ids is not None else None,
            "tsq_raw": tsquery(raw),
            "tsq_norm": tsquery(normalized),
            "qfold": " ".join(raw),
            "qvec": vector,
        }
        if filters is not None:
            params.update(
                category=filters.category,
                gender=filters.gender,
                color=filters.color,
                size=filters.size,
                occasion=filters.occasion,
                price_styles=await _within_price(session, filters),
            )
        result = await session.execute(text(sql), params)
        return [
            Row(
                content_hash=r.content_hash,
                chunk_id=r.chunk_id,
                clause_id=r.clause_id,
                doc_id=r.doc_id,
                revision=r.revision,
                doc_type=r.doc_type,
                title=r.title,
                text=r.text,
                depends_on=tuple(r.depends_on),
                part=r.part,
                lexical=float(r.lex),
                lexical_match=bool(r.lex_match),
                lexical_norm=float(r.lexn),
                lexical_norm_match=bool(r.lexn_match),
                fuzzy=float(r.fuzzy),
                cosine=_cosine(r.cosine, r.cosine_u, unaccented),
                folded_tokens=frozenset(r.text_folded.split()),
            )
            for r in result
        ]

    @staticmethod
    def signals(rows: Sequence[Row], prepared: QueryText) -> Signals:
        wanted = set(content_tokens(prepared.folded_tokens))
        # No content word at all ("còn không shop"): lexical evidence says nothing
        # either way, so coverage does not count against the query.
        ratio, coverage = 0.0, 1.0
        if wanted:
            ratio = max(
                (len(wanted & r.folded_tokens) / len(wanted) for r in rows),
                default=0.0,
            )
            vocabulary = frozenset().union(*(r.folded_tokens for r in rows))
            coverage = len(wanted & vocabulary) / len(wanted)
        return Signals(
            dense_top=max((r.cosine for r in rows), default=0.0),
            lexical_ratio=ratio,
            fuzzy_top=max((r.fuzzy for r in rows), default=0.0),
            coverage=coverage,
        )

    async def _expand(
        self,
        session: AsyncSession,
        pin: Pin,
        as_of: date,
        rows: Sequence[Row],
        ranked: Sequence[Any],
    ) -> tuple[RetrievedClause, ...]:
        """Full clauses for the ranked keys, then their ``depends_on`` closure."""
        best = rrf([ranked])
        top = 1.0 / (RRF_K + 1)
        by_key: dict[Any, list[Row]] = {}
        for row in rows:
            by_key.setdefault(row.key, []).append(row)
        out: list[RetrievedClause] = [
            _clause(by_key[k], best[k] / top, "ranked") for k in ranked
        ]
        have = {(c.doc_type, c.clause_id) for c in out}
        pending = [d for c in out if c.doc_type == "policy" for d in c.depends_on]
        while pending:
            missing = sorted({d for d in pending if ("policy", d) not in have})
            if not missing:
                break
            found = await self._rows(
                session, pin, ("policy",), as_of, clause_ids=missing
            )
            groups: dict[Any, list[Row]] = {}
            for row in found:
                groups.setdefault(row.key, []).append(row)
            pending = []
            for key in sorted(groups, key=lambda k: k[1]):
                clause = _clause(groups[key], 0.0, "depends_on")
                out.append(clause)
                have.add(("policy", clause.clause_id))
                pending.extend(clause.depends_on)
            unresolved = set(missing) - {k[1] for k in groups}
            if unresolved:
                raise IndexNotReady(
                    f"depends_on not in the index: {sorted(unresolved)}"
                )
        return tuple(out)


_DECISION_ORDER = [Decision.ABSTAIN, Decision.CLARIFY, Decision.ANSWER]


def _clause(parts: Sequence[Row], score: float, via: str) -> RetrievedClause:
    ordered = sorted(parts, key=lambda r: r.part)
    first = ordered[0]
    return RetrievedClause(
        clause_id=first.clause_id,
        doc_id=first.doc_id,
        revision=first.revision,
        doc_type=first.doc_type,
        title=first.title,
        text="\n".join(r.text for r in ordered),
        chunk_ids=tuple(r.chunk_id for r in ordered),
        depends_on=first.depends_on,
        score=round(min(max(score, 0.0), 1.0), 4),
        via=via,
    )
