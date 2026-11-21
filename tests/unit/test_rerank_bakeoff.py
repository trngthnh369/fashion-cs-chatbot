"""Reranker bake-off logic, keyless: a fake scorer over a four-chunk corpus."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fashioncs.eval.golden import Action, GoldenItem, Kind
from fashioncs.eval.rerank_bakeoff import (
    ARMS,
    Corpus,
    Form,
    arm_keys,
    batch_drift,
    closes_gap,
    load_table,
    needed_keys,
    reorder,
    save_table,
    score_key,
    score_table,
)
from fashioncs.eval.retrieval_eval import Record
from fashioncs.retrieval.reranker import Scores
from fashioncs.retrieval.search import RankLists, Signals

DAY = date(2026, 11, 20)
ARM = {a.name: a for a in ARMS}


def _chunk(start: date | None = None, end: date | None = None) -> SimpleNamespace:
    return SimpleNamespace(effective_from=start, effective_to=end)


# RET-1 has two chunks; FAQ-9 only came into force after DAY.
CORPUS = Corpus(
    clause=("RET-1", "RET-1", "SHP-2", "FAQ-9"),
    accented=("đổi trả 30 ngày", "hoàn tiền", "giao hàng", "câu hỏi mới"),
    folded=("doi tra 30 ngay", "hoan tien", "giao hang", "cau hoi moi"),
    chunks=(_chunk(), _chunk(), _chunk(), _chunk(start=date(2026, 12, 1))),
)
ITEM = GoldenItem(
    query_id="q1",
    group_id="g1",
    family="f",
    kind=Kind.ANSWERABLE,
    subtype=None,
    query="đổi trả thế nào",
    english="how do returns work",
    as_of=DAY,
    action=Action.ANSWER,
    evidence=("RET-1",),
    filters=None,
    revisions={},
)


def _record(mode: str = "unaccented", ranked: tuple[str, ...] = ("SHP-2",)) -> Record:
    return Record(
        query_id="q1",
        group="f|g1",
        kind="answerable",
        subtype=None,
        variant="no_accent",
        route="policy_faq",
        mode=mode,
        evidence=("RET-1",),
        lists=RankLists((), (), (), ()),
        signals=Signals(0.5, 0.0, 0.0),
        ranked=ranked,
    )


def _table(accented: Sequence[float], folded: Sequence[float]) -> dict[str, Scores]:
    return {
        score_key("accented", "doi tra"): np.array(accented, dtype=np.float32),
        score_key("folded", "doi tra"): np.array(folded, dtype=np.float32),
    }


def test_a_clause_takes_its_best_chunk_and_unlive_chunks_are_never_served() -> None:
    table = _table([0.1, 0.9, 0.5, 9.0], [0.0, 0.0, 0.0, 0.0])

    moved = reorder(_record(), ITEM, ARM["corpus"], CORPUS, table, "doi tra")

    assert moved.ranked == ("RET-1", "SHP-2")  # 0.9 beats 0.5; FAQ-9 not yet live


def test_top8_only_reorders_what_fusion_served() -> None:
    table = _table([0.9, 0.9, 0.1, 0.0], [0.0] * 4)

    moved = reorder(_record(), ITEM, ARM["top8"], CORPUS, table, "doi tra")

    assert moved.ranked == ("SHP-2",)  # RET-1 scores higher but was not in the pool


def test_folded_arms_read_accent_free_docs_only_for_unaccented_queries() -> None:
    table = _table([0.1, 0.1, 0.9, 0.0], [0.9, 0.1, 0.1, 0.0])

    folded = reorder(_record(), ITEM, ARM["corpus_folded"], CORPUS, table, "doi tra")
    accented_mode = reorder(
        _record(mode="accented"), ITEM, ARM["corpus_folded"], CORPUS, table, "doi tra"
    )

    assert folded.ranked[0] == "RET-1"
    assert accented_mode.ranked[0] == "SHP-2"


def test_unaccented_only_arms_leave_other_modes_on_the_fused_order() -> None:
    table = _table([0.9, 0.9, 0.1, 0.0], [0.9, 0.9, 0.1, 0.0])
    english = _record(mode="english", ranked=("SHP-2",))

    kept = reorder(english, ITEM, ARM["corpus_unaccented_only"], CORPUS, table, "x")

    assert kept is english


def test_only_records_whose_ranking_is_read_are_scored() -> None:
    no_evidence = _plain(evidence=())
    product = _plain(route="product")
    records = [_record(), _record(mode="accented"), no_evidence, product]
    queries = {r.key: "doi tra" for r in records}

    keys = needed_keys(records, queries)

    assert keys == [("accented", "doi tra"), ("folded", "doi tra")]


def _plain(**changes: object) -> Record:
    return replace(_record(), **changes)  # type: ignore[arg-type]


def test_saved_scores_are_reused_only_for_the_same_model_and_corpus(
    tmp_path: Path,
) -> None:
    table = _table([1.0, 2.0, 3.0, 4.0], [0.0] * 4)
    meta = {"model": "m", "revision": "r1", "corpus": "c"}
    save_table(table, tmp_path / "m", meta)

    again = load_table(tmp_path / "m", meta)
    other = load_table(tmp_path / "m", {**meta, "revision": "r2"})

    assert again is not None
    assert list(again[score_key("accented", "doi tra")]) == [1.0, 2.0, 3.0, 4.0]
    assert other is None


def test_score_table_scores_each_form_against_its_own_docs() -> None:
    seen: list[tuple[str, tuple[str, ...]]] = []

    def scorer(query: str, docs: Sequence[str]) -> Scores:
        seen.append((query, tuple(docs)))
        return np.zeros(len(docs), dtype=np.float32)

    score_table(scorer, CORPUS, [("accented", "q"), ("folded", "q")])

    assert seen == [("q", CORPUS.accented), ("q", CORPUS.folded)]


def test_batch_drift_is_zero_for_a_scorer_without_padding_effects() -> None:
    def scorer(query: str, docs: Sequence[str]) -> Scores:
        return np.array([len(d) for d in docs], dtype=np.float32)

    assert batch_drift(scorer, "q", ["a", "bbb"]) == 0.0


def test_the_gap_closes_only_without_unaccented_failures_budgets_or_regressions() -> (
    None
):
    assert closes_gap(["teencode.kb_mrr", "typo.kb_mrr"], [])
    assert not closes_gap(["no_accent.kb_recall5"], [])
    assert not closes_gap(["no_accent.variant_gap"], [])
    assert not closes_gap(["typo.hard_negative_wrong"], [])
    assert not closes_gap([], ["english.kb_mrr: 0.8020 -> 0.7000"])


def test_unaccented_keys_come_first_so_a_partial_run_settles_those_arms() -> None:
    accented = replace(_record(mode="accented"), query_id="q2", variant="accented")
    records = [accented, _record()]
    queries = {accented.key: "a", _record().key: "u"}

    keys = needed_keys(records, queries)
    first_two = {score_key(f, q) for f, q in keys[:2]}

    assert keys[:2] == [("accented", "u"), ("folded", "u")]
    assert arm_keys(ARM["corpus_folded_unaccented_only"], records, queries) <= (
        first_two
    )
    assert score_key("accented", "a") in arm_keys(ARM["corpus"], records, queries)


def test_score_table_resumes_saved_scores_and_checkpoints_new_ones() -> None:
    asked: list[str] = []
    saves: list[tuple[int, int]] = []

    def scorer(query: str, docs: Sequence[str]) -> Scores:
        asked.append(query)
        return np.zeros(len(docs), dtype=np.float32)

    done = {score_key("accented", "a"): np.ones(4, dtype=np.float32)}
    keys: list[tuple[Form, str]] = [
        ("accented", "a"),
        ("accented", "b"),
        ("accented", "c"),
    ]

    table = score_table(
        scorer, CORPUS, keys, done, lambda t, n, todo: saves.append((n, todo)), every=1
    )

    assert asked == ["b", "c"]  # "a" came from the saved table
    assert saves == [(1, 2), (2, 2)]
    assert list(table[score_key("accented", "a")]) == [1.0] * 4
