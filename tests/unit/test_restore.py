"""Accent restoration: diacritics only, word for word, and the port enforces it."""

from __future__ import annotations

import unicodedata
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from fashioncs.config import Settings
from fashioncs.knowledge.normalize import QueryText, load_teencode, prepare_query
from fashioncs.knowledge.restore import (
    is_restoration,
    restore_accents,
    restores_word,
)
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.retrieval.adapters import IndexedPolicyLookup, IndexedProductSearch
from fashioncs.retrieval.search import IndexNotReady, Pin
from fashioncs.tools.base import (
    FixedClock,
    ToolContext,
    ToolError,
    ToolLimits,
    VerifiedCaller,
)
from fashioncs.tools.ports import PolicyQuery, SearchInput

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[2] / "knowledge" / "teencode.yaml"
)


def test_a_pure_accent_restoration_is_accepted() -> None:
    assert restore_accents("ao so mi linen trang", "áo sơ mi linen trắng") == (
        "áo sơ mi linen trắng"
    )


def test_an_expanded_abbreviation_falls_back_to_the_typed_word() -> None:
    restored = restore_accents("con size M ko a", "còn size M không ạ")

    assert restored == "còn size M ko ạ"


def test_a_changed_word_keeps_the_typed_word() -> None:
    assert restore_accents("ao so mi trang", "quần sơ mi trắng") == "ao sơ mi trắng"


def test_a_different_word_count_is_rejected_whole() -> None:
    assert restore_accents("ao so mi", "áo sơ mi trắng") is None


def test_an_accented_message_needs_no_restoration() -> None:
    assert restore_accents("áo so mi", "áo sơ mi") is None


def test_a_proposal_that_adds_no_accent_is_dropped() -> None:
    assert restore_accents("size M", "size M") is None
    assert restore_accents("size M", None) is None


def test_a_restoration_keeps_the_negation_constraint() -> None:
    raw = "khong lay mau den size M ko"
    restored = restore_accents(raw, "không lấy màu đen size M không")
    assert restored is not None

    typed_c = prepare_query(raw, TEENCODE).constraints
    restored_c = prepare_query(restored, TEENCODE).constraints
    assert typed_c.negated is restored_c.negated is True
    assert (typed_c.style_codes, typed_c.order_ids) == (
        restored_c.style_codes,
        restored_c.order_ids,
    )


def test_is_restoration_pairs_each_word_restored_or_as_typed() -> None:
    assert is_restoration("ao so mi, size M?", "áo sơ mi, size M?")
    assert is_restoration("ao so mi ko", "áo sơ mi ko")
    assert not is_restoration("ao so mi", "quan jean")
    assert not is_restoration("ao so mi", "áo sơ mi trắng")


@pytest.mark.parametrize(
    ("typed", "proposed"),
    [
        ("ao", "ao\U0001f600"),  # padding that folds away
        ("ao", "áó́"),  # stacked combining marks
        ("khoac", "khoáć"),  # a mark on a consonant
        ("Ao", "áo"),  # re-cased
        ("30", "30!!!"),  # glued punctuation
        ("!!", ".."),  # punctuation-only words fold to nothing
    ],
)
def test_anything_but_vietnamese_diacritics_is_refused(
    typed: str, proposed: str
) -> None:
    assert not restores_word(typed, proposed)
    assert restore_accents(typed, proposed) is None


def test_a_decomposed_proposal_is_kept_in_nfc() -> None:
    restored = restore_accents("ao so mi", unicodedata.normalize("NFD", "áo sơ mi"))

    assert restored == unicodedata.normalize("NFC", "áo sơ mi")


def test_an_accepted_restoration_is_never_longer_than_the_typed_text() -> None:
    raw = "ao khoac chan bong size M khong lay mau den"
    restored = restore_accents(raw, "áo khoác chần bông size M không lấy màu đen")

    assert restored is not None
    assert len(restored) == len(raw)


@pytest.mark.parametrize("model", [SearchInput, PolicyQuery])
def test_the_ports_accept_only_an_accent_restoration(
    model: type[SearchInput] | type[PolicyQuery],
) -> None:
    ok = model(query="doi tra hang sale", restored_query="đổi trả hàng sale")
    assert ok.restored_query == "đổi trả hàng sale"

    with pytest.raises(ValidationError, match="same words"):
        model(query="doi tra hang sale", restored_query="hoàn tiền hàng sale")


# --- the indexed adapters hand the restoration to the retriever ---------------------


@dataclass
class RecordingRetriever:
    """Records what the adapter asked for, then reports the index as not ready."""

    seen: list[dict[str, Any]] = field(default_factory=list)

    def prepare(self, query: str) -> QueryText:
        return prepare_query(query, TEENCODE)

    async def retrieve(
        self, session: object, pin: Pin, route: str, query: str, **kwargs: Any
    ) -> object:
        self.seen.append({"route": route, "query": query, **kwargs})
        raise IndexNotReady("recorded")


@asynccontextmanager
async def _no_session() -> AsyncIterator[None]:
    yield None


def _ctx(knowledge: KnowledgeBase) -> ToolContext:
    day = date(2026, 11, 20)
    return ToolContext(
        app_mode="test",
        sessions=cast(Any, _no_session),
        clock=FixedClock(datetime(2026, 11, 20, 13, tzinfo=UTC)),
        conversation_id="conv-1",
        caller=VerifiedCaller("simulator", "page", "user"),
        knowledge=knowledge,
        policy=PolicyContext.general(knowledge, day),
        build_id="build-test",
        inbound_hwm=0,
        limits=ToolLimits.from_settings(Settings(_env_file=None)),
        product_search=cast(Any, None),
        policy_lookup=cast(Any, None),
    )


PIN = Pin(build_id="b-1", generation_id=1, knowledge_hash="k", catalog_hash="c")


async def test_the_policy_adapter_embeds_the_restoration(
    knowledge: KnowledgeBase,
) -> None:
    retriever = RecordingRetriever()
    lookup = IndexedPolicyLookup(cast(Any, retriever), "k", pin=PIN)
    query = PolicyQuery(
        query="hang sale co doi ko", restored_query="hàng sale có đổi ko"
    )

    with pytest.raises(ToolError):
        await lookup.lookup(query, _ctx(knowledge))

    (seen,) = retriever.seen
    assert seen["query"] == "hang sale co doi ko"
    assert seen["normalized_query"] == "hàng sale có đổi ko"


async def test_the_product_adapter_embeds_the_restoration(
    knowledge: KnowledgeBase,
) -> None:
    retriever = RecordingRetriever()
    search = IndexedProductSearch(cast(Any, retriever), "c", pin=PIN)
    query = SearchInput(query="ao khoac chan bong", restored_query="áo khoác chần bông")

    with pytest.raises(ToolError):
        await search.search(query, _ctx(knowledge))

    (seen,) = retriever.seen
    assert seen["normalized_query"] == "áo khoác chần bông"
