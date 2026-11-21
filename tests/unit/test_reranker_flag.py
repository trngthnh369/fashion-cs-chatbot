"""The optional reranker flag: off by default, and when on, the bake-off's top8 arm."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from fashioncs.config import Settings
from fashioncs.eval.cache import cache_dir
from fashioncs.knowledge.normalize import Teencode, prepare_query
from fashioncs.retrieval import search
from fashioncs.retrieval.encoder import CachedEncoder
from fashioncs.retrieval.generations import Fusion, generation_1
from fashioncs.retrieval.reranker import RERANKERS, configured_reranker
from fashioncs.retrieval.search import (
    RERANK_ROUTE,
    Pin,
    RankLists,
    Retriever,
    Row,
    rerank_top,
)
from fashioncs.tools.ports import Decision

ROOT = Path(__file__).resolve().parents[2]


class FakeReranker:
    """Logits from a fixed table keyed by chunk text; records every call."""

    def __init__(self, logits: dict[str, float]) -> None:
        self.logits = logits
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        self.calls.append((query, tuple(docs)))
        return [self.logits[d] for d in docs]


def _row(clause: str, text: str, part: int = 1) -> Row:
    return Row(
        content_hash=f"h-{clause}-{part}",
        chunk_id=f"{clause}@r1#{part}",
        clause_id=clause,
        doc_id="d",
        revision=1,
        doc_type="policy",
        title="t",
        text=text,
        depends_on=(),
        part=part,
        lexical=0.0,
        lexical_match=False,
        lexical_norm=0.0,
        lexical_norm_match=False,
        fuzzy=0.0,
        cosine=0.0,
        folded_tokens=frozenset(),
    )


def _key(clause: str) -> tuple[str, str, int]:
    return ("d", clause, 1)


def test_settings_reranker_defaults_off() -> None:
    assert Settings(_env_file=None).reranker is None


def test_settings_reranker_accepts_a_known_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = next(iter(RERANKERS))
    monkeypatch.setenv("FASHIONCS_RERANKER", name)

    assert Settings(_env_file=None).reranker == name


def test_settings_reranker_rejects_an_unknown_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FASHIONCS_RERANKER", "no-such-model")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_an_unset_flag_loads_no_reranker() -> None:
    assert configured_reranker(Settings(_env_file=None).reranker) is None


def test_rerank_top_orders_the_pool_by_each_clauses_best_chunk() -> None:
    rows = [
        _row("A", "a1"),
        _row("B", "b1"),
        _row("B", "b2", part=2),
        _row("C", "c1"),
        _row("Z", "z1"),  # not in the fused pool
    ]
    fake = FakeReranker({"a1": 0.1, "b1": -2.0, "b2": 3.0, "c1": 1.0, "z1": 9.0})

    ranked = rerank_top(fake, "tra hang", rows, [_key("A"), _key("B"), _key("C")])

    assert ranked == [_key("B"), _key("C"), _key("A")]
    assert fake.calls == [("tra hang", ("a1", "b1", "b2", "c1"))]


def test_rerank_top_breaks_ties_on_the_clause_id() -> None:
    rows = [_row("B", "b"), _row("A", "a")]
    fake = FakeReranker({"a": 1.0, "b": 1.0})

    assert rerank_top(fake, "q", rows, [_key("B"), _key("A")]) == [
        _key("A"),
        _key("B"),
    ]


def _retriever(
    monkeypatch: pytest.MonkeyPatch, reranker: FakeReranker | None
) -> tuple[Retriever, list[list[Any]]]:
    """A retriever whose SQL and clause expansion are stubbed; records the order."""
    generation = generation_1()
    encoder = CachedEncoder(generation.spec, cache_dir(generation, ROOT))
    retriever = Retriever(generation, encoder, Teencode({}), reranker=reranker)
    rows = [_row("A", "a"), _row("B", "b")]
    lists = RankLists((_key("A"), _key("B")), (), (), ())
    served: list[list[Any]] = []

    async def candidates(*args: Any, **kwargs: Any) -> Any:
        return rows, lists, prepare_query("tra hang", Teencode({}))

    async def expand(
        session: Any, pin: Any, as_of: Any, rows_: Any, ranked: Sequence[Any]
    ) -> tuple[()]:
        served.append(list(ranked))
        return ()

    monkeypatch.setattr(retriever, "candidates", candidates)
    monkeypatch.setattr(retriever, "_expand", expand)
    monkeypatch.setattr(search, "decide", lambda signals, thresholds: Decision.ANSWER)
    return retriever, served


async def _serve(retriever: Retriever, route: str) -> None:
    pin = Pin(build_id="b", generation_id=1, knowledge_hash="k", catalog_hash="c")
    await retriever.retrieve(
        None,  # type: ignore[arg-type]  # the SQL is stubbed
        pin,
        route,
        "tra hang",
        date(2026, 11, 22),
        fusion=Fusion(),
    )


async def test_retrieve_without_a_reranker_serves_the_fused_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever, served = _retriever(monkeypatch, None)

    await _serve(retriever, RERANK_ROUTE)

    assert served == [[_key("A"), _key("B")]]


async def test_retrieve_with_a_reranker_reorders_policy_faq_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeReranker({"a": 0.0, "b": 5.0})
    retriever, served = _retriever(monkeypatch, fake)

    await _serve(retriever, RERANK_ROUTE)
    await _serve(retriever, "product")

    assert served == [[_key("B"), _key("A")], [_key("A"), _key("B")]]
    assert len(fake.calls) == 1
