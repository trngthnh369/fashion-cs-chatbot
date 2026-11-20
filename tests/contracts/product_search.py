"""Contract every ``ProductSearch`` implementation must pass (fake now, Phase 3 later).

Subclass ``ProductSearchContract`` in a ``test_*.py`` module and provide the
fixtures ``search_impl`` (the implementation), ``search_ctx`` (a ``ToolContext``
whose ``product_search`` is that implementation) and ``catalog`` (the dataset the
implementation indexes).
"""

from __future__ import annotations

from typing import Any

import pytest

from fashioncs.data.catalog import Catalog
from fashioncs.data.dataset import Dataset
from fashioncs.tools.base import Ok, ToolContext
from fashioncs.tools.ports import (
    Decision,
    ProductSearch,
    SearchCandidate,
    SearchFilters,
    SearchInput,
    SearchResult,
    search_products,
)

NONSENSE = "qwxz plmokn zzzyx"


def _styles(catalog: Dataset) -> dict[str, dict[str, Any]]:
    return {s["style_code"]: s for s in catalog.tables["styles"]}


def _variants(catalog: Dataset, style_code: str) -> list[dict[str, Any]]:
    return [v for v in catalog.tables["variants"] if v["style_code"] == style_code]


async def _search(ctx: ToolContext, **kwargs: Any) -> SearchResult:
    result = await search_products(SearchInput(**kwargs), ctx)
    assert isinstance(result, Ok), result
    return result.data


class ProductSearchContract:
    async def test_results_are_bounded_scored_and_ranked(
        self, search_ctx: ToolContext
    ) -> None:
        data = await _search(search_ctx, query="áo sơ mi", limit=3)

        assert len(data.candidates) <= 3
        scores = [c.score for c in data.candidates]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)

    async def test_an_exact_style_name_is_answered_first(
        self, search_ctx: ToolContext, catalog: Dataset
    ) -> None:
        style = next(s for s in catalog.tables["styles"] if s["active"])

        data = await _search(search_ctx, query=style["name"])

        assert data.decision is Decision.ANSWER
        assert style["style_code"] in {c.style_code for c in data.candidates}

    async def test_inactive_styles_are_never_returned(
        self, search_ctx: ToolContext, catalog: Dataset
    ) -> None:
        inactive = [s for s in catalog.tables["styles"] if not s["active"]]
        assert inactive, "the dataset keeps discontinued styles on purpose"

        for style in inactive:
            data = await _search(search_ctx, query=style["name"], limit=10)
            assert style["style_code"] not in {c.style_code for c in data.candidates}

    @pytest.mark.parametrize(
        "filters",
        [
            {"category": "QT"},
            {"gender": "women"},
            {"color": "BLK"},
            {"size": "XS"},
            {"occasion": "work"},
            {"max_price": 400_000},
        ],
    )
    async def test_filters_are_applied_before_ranking(
        self,
        search_ctx: ToolContext,
        catalog: Dataset,
        filters: dict[str, Any],
    ) -> None:
        data = await _search(
            search_ctx, query="áo quần đầm", filters=SearchFilters(**filters), limit=10
        )

        styles = _styles(catalog)
        for candidate in data.candidates:
            style = styles[candidate.style_code]
            variants = _variants(catalog, candidate.style_code)
            if "category" in filters:
                assert style["category_code"] == filters["category"]
            if "gender" in filters:
                assert style["gender"] in (filters["gender"], "unisex")
            if "color" in filters:
                assert filters["color"] in {v["color_code"] for v in variants}
            if "size" in filters:
                assert filters["size"] in {v["size"] for v in variants}
            if "occasion" in filters:
                assert filters["occasion"] in style["occasion_tags"]
            if "max_price" in filters:
                # The price the customer pays now, promotions applied.
                paid = Catalog(catalog.tables).paid_floor(
                    candidate.style_code, search_ctx.now()
                )
                assert paid is not None
                assert paid <= filters["max_price"]

    async def test_an_unrelated_query_abstains_with_no_candidates(
        self, search_ctx: ToolContext
    ) -> None:
        data = await _search(search_ctx, query=NONSENSE)

        assert data.decision is Decision.ABSTAIN
        assert data.candidates == ()

    async def test_results_are_deterministic(self, search_ctx: ToolContext) -> None:
        first = await _search(search_ctx, query="quần jeans xanh", limit=5)
        second = await _search(search_ctx, query="quần jeans xanh", limit=5)

        assert first == second

    def test_candidates_carry_no_price_or_stock(
        self, search_impl: ProductSearch
    ) -> None:
        fields = set(SearchCandidate.model_fields)

        assert fields == {"style_code", "name", "score", "match_reason"}
