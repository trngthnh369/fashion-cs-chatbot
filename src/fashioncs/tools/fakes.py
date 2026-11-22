"""In-memory fakes of the retrieval ports: keyword overlap over the synthetic catalog
and the policy snapshot. They honour the same contracts as the Phase 3 retrievers,
so the engine can be built and tested before retrieval exists.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from fashioncs.data.catalog import Catalog
from fashioncs.data.dataset import Dataset
from fashioncs.knowledge.chunks import render_params
from fashioncs.knowledge.normalize import tokens
from fashioncs.knowledge.snapshot import snapshot_at
from fashioncs.knowledge.sources import Clause, PolicyRevision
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

ANSWER_SCORE = 0.5
CLARIFY_SCORE = 0.2
POLICY_TOP_K = 3


def decide(top_score: float) -> Decision:
    if top_score >= ANSWER_SCORE:
        return Decision.ANSWER
    if top_score >= CLARIFY_SCORE:
        return Decision.CLARIFY
    return Decision.ABSTAIN


def overlap(query: Sequence[str], document: Iterable[str]) -> float:
    """Share of distinct query tokens present in the document, in [0, 1]."""
    wanted = set(query)
    if not wanted:
        return 0.0
    return len(wanted & set(document)) / len(wanted)


@dataclass(frozen=True, slots=True)
class ProductDoc:
    style_code: str
    name: str
    category: str
    gender: str
    colors: frozenset[str]
    sizes: frozenset[str]
    occasions: frozenset[str]
    min_price: int
    active: bool
    words: tuple[str, ...]


class FakeProductSearch:
    """Keyword search over styles; filters first, inactive styles never returned."""

    def __init__(
        self, docs: Sequence[ProductDoc], catalog: Catalog | None = None
    ) -> None:
        self.docs = tuple(docs)
        # With a catalog, max_price compares the price paid now (promotions
        # applied), like the real port; without one, the docs' list price.
        self.catalog = catalog

    @classmethod
    def from_dataset(cls, dataset: Dataset) -> FakeProductSearch:
        tables = dataset.tables
        categories = {c["category_code"]: c for c in tables["categories"]}
        prices: dict[str, int] = {}
        for row in tables["prices"]:
            if row["valid_to"] is None:
                prices[row["sku"]] = row["list_price"]
        docs: list[ProductDoc] = []
        for style in tables["styles"]:
            variants = [
                v for v in tables["variants"] if v["style_code"] == style["style_code"]
            ]
            category = categories[style["category_code"]]
            text = " ".join(
                [
                    style["name"],
                    category["name_vi"],
                    category["name_en"],
                    style["description"],
                    *(v["color_name"] for v in variants),
                ]
            )
            docs.append(
                ProductDoc(
                    style_code=style["style_code"],
                    name=style["name"],
                    category=style["category_code"],
                    gender=style["gender"],
                    colors=frozenset(v["color_code"] for v in variants),
                    sizes=frozenset(v["size"] for v in variants),
                    occasions=frozenset(style["occasion_tags"]),
                    min_price=min(prices[v["sku"]] for v in variants),
                    active=style["active"],
                    words=tuple(tokens(text)),
                )
            )
        return cls(docs, Catalog(tables))

    def _price(self, doc: ProductDoc, at: datetime) -> int | None:
        if self.catalog is None:
            return doc.min_price
        return self.catalog.paid_floor(doc.style_code, at)

    def _passes(self, doc: ProductDoc, inp: SearchInput, at: datetime) -> bool:
        f = inp.filters
        price = self._price(doc, at) if f.max_price is not None else None
        return (
            doc.active
            and (f.category is None or doc.category == f.category)
            and (f.gender is None or doc.gender in (f.gender, "unisex"))
            and (f.color is None or f.color in doc.colors)
            and (f.size is None or f.size in doc.sizes)
            and (f.max_price is None or (price is not None and price <= f.max_price))
            and (f.occasion is None or f.occasion in doc.occasions)
        )

    async def search(self, inp: SearchInput, ctx: ToolContext) -> Ok[SearchResult]:
        query = tokens(inp.query)
        scored = sorted(
            (
                (overlap(query, doc.words), doc)
                for doc in self.docs
                if self._passes(doc, inp, ctx.now())
            ),
            key=lambda pair: (-pair[0], pair[1].style_code),
        )
        hits = [(s, d) for s, d in scored if s > 0][: inp.limit]
        decision = decide(hits[0][0] if hits else 0.0)
        candidates = (
            ()
            if decision is Decision.ABSTAIN
            else tuple(
                SearchCandidate(
                    style_code=d.style_code,
                    name=d.name,
                    score=round(s, 4),
                    match_reason="keyword_overlap",
                )
                for s, d in hits
            )
        )
        return ok(SearchResult(candidates=candidates, decision=decision), ctx, "fake")


def _clause_tokens(clause: Clause) -> list[str]:
    return tokens(f"{clause.title} {clause.text}")


class FakePolicyLookup:
    """Keyword lookup within the snapshot in force on ``as_of``.

    Returns the top clauses plus their ``depends_on`` closure, which may cross
    documents (a sale exclusion pulls in the exchange clause it refers to).
    """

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
        index = {c.clause_id: (r, c) for r, c in snapshot.clauses()}
        query = tokens(inp.query)
        scored = sorted(
            (
                (overlap(query, _clause_tokens(c)), r, c)
                for r, c in snapshot.clauses()
                if inp.topic is None or r.doc_id == inp.topic
            ),
            key=lambda entry: (-entry[0], entry[2].clause_id),
        )
        top = [(s, r, c) for s, r, c in scored if s > 0][:POLICY_TOP_K]
        decision = decide(top[0][0] if top else 0.0)
        chosen: dict[str, tuple[PolicyRevision, Clause]] = {}
        if decision is not Decision.ABSTAIN:
            pending = [c.clause_id for _, _, c in top]
            while pending:
                clause_id = pending.pop(0)
                if clause_id in chosen or clause_id not in index:
                    continue
                chosen[clause_id] = index[clause_id]
                pending.extend(index[clause_id][1].depends_on)
        result = PolicyResult(
            snapshot_id=snapshot.snapshot_id,
            as_of=day,
            clauses=tuple(
                PolicyClause(
                    clause_id=c.clause_id,
                    doc_id=r.doc_id,
                    revision=r.revision,
                    title=c.title,
                    # Rendered as the indexed port does (``retrieval.adapters``).
                    text=render_params(c.text, r.params),
                    depends_on=c.depends_on,
                )
                for r, c in chosen.values()
            ),
            decision=decision,
        )
        return ok(result, ctx, f"fake:policy:{snapshot.snapshot_id}")
