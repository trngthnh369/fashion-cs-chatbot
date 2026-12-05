"""Retrieval-backed tools: typed ports here, fakes in ``tools.fakes``, real in Phase 3.

The engine depends only on these ports; ``ToolContext`` carries the implementation.
Both implementations must pass the shared contract suites in ``tests/contracts``.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Protocol, Self

from pydantic import Field, model_validator

from fashioncs.knowledge.restore import is_normalization
from fashioncs.tools.base import Ok, Schema, ToolContext, ToolKind, tool
from fashioncs.tools.fields import SizeCode

MAX_SEARCH_LIMIT = 10
RESTORED_NOT_SAME_WORDS = (
    "restored_query must be the query with accents added, teencode expanded or a "
    "typo repaired only"
)


class RestorableQuery(Schema):
    """A customer query plus, optionally, its normalized form.

    ``restored_query`` is the typed words with diacritics added, teencode keys
    replaced by their table expansion and, in accented text, a mistyped word
    repaired by one edit (Phase 4's understanding step,
    ``knowledge.restore.normalize_query``); retrieval embeds it while lexical search
    keeps the typed words. Anything else is rejected here, so no caller, a
    model-driven tool loop included, can steer retrieval with a rewrite.
    """

    query: str
    restored_query: str | None = None

    @model_validator(mode="after")
    def _restoration_only(self) -> Self:
        if self.restored_query is not None and not is_normalization(
            self.query, self.restored_query
        ):
            raise ValueError(RESTORED_NOT_SAME_WORDS)
        return self


class Decision(StrEnum):
    """Phase 3's answer decision: answer, ask to clarify, or abstain."""

    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


# --- search_products ----------------------------------------------------------------


class SearchFilters(Schema):
    category: str | None = Field(default=None, max_length=8)
    gender: str | None = Field(default=None, pattern=r"^(men|women|unisex)$")
    color: str | None = Field(default=None, max_length=8)
    size: SizeCode | None = None
    max_price: int | None = Field(default=None, gt=0)
    occasion: str | None = Field(default=None, max_length=16)


class SearchInput(RestorableQuery):
    query: str = Field(min_length=1, max_length=200)
    restored_query: str | None = Field(default=None, min_length=1, max_length=200)
    filters: SearchFilters = SearchFilters()
    limit: int = Field(default=5, ge=1, le=MAX_SEARCH_LIMIT)


class SearchCandidate(Schema):
    """A matching style; never a price or a stock level (other tools own those)."""

    style_code: str
    name: str
    score: float = Field(ge=0.0, le=1.0)
    match_reason: str


class SearchResult(Schema):
    candidates: tuple[SearchCandidate, ...]
    decision: Decision


class ProductSearch(Protocol):
    async def search(self, inp: SearchInput, ctx: ToolContext) -> Ok[SearchResult]: ...


@tool("search_products", ToolKind.READ, SearchInput, SearchResult)
async def search_products(inp: SearchInput, ctx: ToolContext) -> Ok[SearchResult]:
    return await ctx.product_search.search(inp, ctx)


# --- lookup_policy ------------------------------------------------------------------


class PolicyQuery(RestorableQuery):
    query: str = Field(min_length=1, max_length=300)
    restored_query: str | None = Field(default=None, min_length=1, max_length=300)
    topic: str | None = Field(default=None, pattern=r"^[a-z_]{2,32}$")
    as_of: date | None = None  # Vietnam-local date; default is the context's today


class PolicyClause(Schema):
    clause_id: str
    doc_id: str
    revision: int
    title: str
    text: str
    depends_on: tuple[str, ...]


class PolicyResult(Schema):
    snapshot_id: str
    as_of: date
    clauses: tuple[PolicyClause, ...]
    decision: Decision


class PolicyLookup(Protocol):
    async def lookup(self, inp: PolicyQuery, ctx: ToolContext) -> Ok[PolicyResult]: ...


@tool("lookup_policy", ToolKind.READ, PolicyQuery, PolicyResult)
async def lookup_policy(inp: PolicyQuery, ctx: ToolContext) -> Ok[PolicyResult]:
    return await ctx.policy_lookup.lookup(inp, ctx)
