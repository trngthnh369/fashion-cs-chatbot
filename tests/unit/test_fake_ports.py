"""The fakes of the retrieval ports pass the shared contracts."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, cast

import pytest

from contracts.policy_lookup import PolicyLookupContract
from contracts.product_search import ProductSearchContract
from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.tools.base import (
    FixedClock,
    MemoryTrace,
    ToolContext,
    ToolLimits,
    VerifiedCaller,
)
from fashioncs.tools.fakes import FakePolicyLookup, FakeProductSearch, decide
from fashioncs.tools.ports import Decision, ProductSearch

NOW = datetime(2026, 11, 20, 13, tzinfo=UTC)


def _ctx(
    knowledge: KnowledgeBase, search: ProductSearch, lookup: FakePolicyLookup
) -> ToolContext:
    return ToolContext(
        app_mode="test",
        sessions=cast(Any, None),
        clock=FixedClock(NOW),
        conversation_id="conv-1",
        caller=VerifiedCaller("simulator", "page", "user"),
        knowledge=knowledge,
        policy=PolicyContext.general(knowledge, date(2026, 11, 20)),
        build_id="build-test",
        inbound_hwm=0,
        limits=ToolLimits.from_settings(Settings(_env_file=None)),
        product_search=search,
        policy_lookup=lookup,
        trace=MemoryTrace(),
    )


@pytest.fixture(scope="module")
def fake_search(dataset: Dataset) -> FakeProductSearch:
    return FakeProductSearch.from_dataset(dataset)


class TestFakeProductSearch(ProductSearchContract):
    @pytest.fixture
    def search_impl(self, fake_search: FakeProductSearch) -> ProductSearch:
        return fake_search

    @pytest.fixture
    def catalog(self, dataset: Dataset) -> Dataset:
        return dataset

    @pytest.fixture
    def search_ctx(
        self, knowledge: KnowledgeBase, search_impl: ProductSearch
    ) -> ToolContext:
        return _ctx(knowledge, search_impl, FakePolicyLookup())


class TestFakePolicyLookup(PolicyLookupContract):
    @pytest.fixture
    def policy_ctx(
        self, knowledge: KnowledgeBase, fake_search: FakeProductSearch
    ) -> ToolContext:
        return _ctx(knowledge, fake_search, FakePolicyLookup())


@pytest.mark.parametrize(
    ("score", "decision"),
    [(0.5, Decision.ANSWER), (0.2, Decision.CLARIFY), (0.19, Decision.ABSTAIN)],
)
def test_decision_thresholds(score: float, decision: Decision) -> None:
    assert decide(score) is decision
