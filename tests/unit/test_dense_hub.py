"""The dense hub penalty: ordering only, off at weight 0, loaded loudly."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from fashioncs.retrieval import generations
from fashioncs.retrieval.generations import generation_1, load_dense_hub
from fashioncs.retrieval.search import (
    Row,
    _clause_order,
    _dense_order,
    hub_scores,
    rank_lists,
)


def _row(clause: str, cosine: float, content_hash: str) -> Row:
    return Row(
        content_hash=content_hash,
        chunk_id=f"{clause}@r1",
        clause_id=clause,
        doc_id="d",
        revision=1,
        doc_type="faq",
        title="t",
        text="tra hang",
        depends_on=(),
        part=1,
        lexical=0.0,
        lexical_match=False,
        lexical_norm=0.0,
        lexical_norm_match=False,
        fuzzy=0.0,
        cosine=cosine,
        folded_tokens=frozenset({"tra", "hang"}),
    )


ROWS = [_row("HUB", 0.62, "h-hub"), _row("SPECIFIC", 0.60, "h-spec")]
HUBS = {"h-hub": 0.60, "h-spec": 0.45}


def test_weight_zero_in_the_hub_order_matches_the_plain_cosine_order() -> None:
    # Ties on cosine and two parts of one clause: the tie-break and the clause
    # dedup of the hub order must be the plain order's exactly.
    rows = [
        replace(_row("B", 0.60, "h-b"), chunk_id="B@r1#2", part=2),
        _row("A", 0.60, "h-a"),
        _row("B", 0.60, "h-b1"),
        _row("C", 0.70, "h-c"),
    ]

    plain = _clause_order(rows, "cosine", 10)

    assert _dense_order(rows, HUBS, 0.0, 10) == plain
    assert _dense_order(rows, {}, 0.155, 10) == plain
    assert [k[1] for k in plain] == ["C", "A", "B"]


def test_a_hub_chunk_loses_its_lead_to_the_specific_clause() -> None:
    plain = rank_lists(ROWS, False).dense
    penalized = rank_lists(ROWS, False, HUBS, 0.155).dense

    assert [k[1] for k in plain] == ["HUB", "SPECIFIC"]
    assert [k[1] for k in penalized] == ["SPECIFIC", "HUB"]


def test_only_the_dense_list_moves() -> None:
    plain = rank_lists(ROWS, False)
    penalized = rank_lists(ROWS, False, HUBS, 0.155)

    assert (plain.lexical, plain.lexical_norm, plain.fuzzy) == (
        penalized.lexical,
        penalized.lexical_norm,
        penalized.fuzzy,
    )


def test_hub_scores_are_the_mean_cosine_to_every_other_chunk() -> None:
    scores = hub_scores(["a", "b", "c"], [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    assert scores["a"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert scores["c"] == pytest.approx(0.0)
    assert hub_scores(["only"], [[1.0, 0.0]]) == {"only": 0.0}


def test_a_zero_embedding_fails_instead_of_scrambling_the_order() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        hub_scores(["a", "b"], [[1.0, 0.0], [0.0, 0.0]])


def test_generation_1_ships_the_penalty_off() -> None:
    # Off by decision 2026-11-22: the dev gain did not meet the pre-registered
    # test criterion (phase-03-rag.md, "Accented-mode ranking").
    g = generation_1()
    assert g.dense_hub_for("policy_faq", "accented") == 0.0
    assert g.dense_hub_for("policy_faq", "unaccented") == 0.0
    assert g.dense_hub_for("product", "accented") == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"policy_faq:loud": 0.1},
        {"nowhere:accented": 0.1},
        {"policy_faq:accented": 1.5},
        {"policy_faq:accented": -0.1},
        {"policy_faq:accented": "0.1"},
        {"policy_faq:accented": True},
    ],
)
def test_a_bad_dense_hub_entry_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: dict[str, object]
) -> None:
    (tmp_path / "g9.json").write_text(json.dumps({"dense_hub": bad}), encoding="utf-8")
    monkeypatch.setattr(generations, "THRESHOLDS_DIR", tmp_path)

    with pytest.raises(ValueError, match="dense_hub"):
        load_dense_hub(9)
