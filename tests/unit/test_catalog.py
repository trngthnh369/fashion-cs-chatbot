"""Shipping fee and sale-item rules shared by the generator, validator and tools."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from fashioncs.data.catalog import Catalog, sale_items_refundable, shipping_fee
from fashioncs.data.dataset import TABLE_ORDER, Dataset
from fashioncs.data.load import LOADED_TABLES
from fashioncs.db.models import CONTROL_TABLES, INDEX_TABLES, SEEDED_TABLES, Base
from fashioncs.knowledge.sources import KnowledgeBase

AT = datetime(2026, 11, 15, 3, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def threshold(knowledge: KnowledgeBase) -> int:
    params = knowledge.revision_at("shipping", date(2026, 11, 15)).params
    return int(params["free_shipping_threshold_vnd"])


def _fee(dataset: Dataset, kb: KnowledgeBase, method: str, subtotal: int) -> bool:
    _, _, free = shipping_fee(
        Catalog(dataset.tables),
        kb,
        city="Hà Nội",
        method=method,
        subtotal=subtotal,
        at=AT,
    )
    return free


def test_free_shipping_starts_exactly_at_the_threshold(
    dataset: Dataset, knowledge: KnowledgeBase, threshold: int
) -> None:
    assert _fee(dataset, knowledge, "standard", threshold)
    assert not _fee(dataset, knowledge, "standard", threshold - 1_000)


def test_free_shipping_never_applies_to_express(
    dataset: Dataset, knowledge: KnowledgeBase, threshold: int
) -> None:
    assert not _fee(dataset, knowledge, "express", threshold * 2)


def test_sale_items_become_non_refundable_with_returns_r2(
    knowledge: KnowledgeBase,
) -> None:
    assert sale_items_refundable(knowledge, date(2026, 9, 30))
    assert not sale_items_refundable(knowledge, date(2026, 10, 1))


def test_seed_loads_and_truncates_exactly_the_mapped_tables() -> None:
    assert len(set(LOADED_TABLES)) == len(LOADED_TABLES)
    assert not set(LOADED_TABLES) & set(INDEX_TABLES)  # a load never wipes the index
    # nor the kill switch: a reseed must never switch a silenced bot back on
    assert not set(LOADED_TABLES) & set(CONTROL_TABLES)
    mapped = set(LOADED_TABLES) | set(INDEX_TABLES) | set(CONTROL_TABLES)
    assert mapped == set(Base.metadata.tables)
    assert tuple(SEEDED_TABLES) == TABLE_ORDER  # parents before children


def test_the_price_filter_compares_the_sale_price(dataset: Dataset) -> None:
    # OT007 lists at 989k; P-WINTER26 (20% off jackets) sells it under 800k.
    catalog = Catalog(dataset.tables)
    at = datetime(2026, 11, 20, 5, tzinfo=UTC)
    paid = catalog.paid_floor("OT007", at)
    listed = min(
        catalog.list_price(sku, at)
        for sku, v in catalog.variants.items()
        if v["style_code"] == "OT007"
    )
    assert paid is not None
    assert paid < 800_000 < listed
