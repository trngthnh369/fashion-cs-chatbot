"""The dev gate, the baseline check, threshold tuning and the golden checksum."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pytest

from fashioncs.eval.golden import Action, GoldenItem, GoldenSet, Kind
from fashioncs.eval.retrieval_eval import (
    ALL_VARIANTS,
    Record,
    gate,
    regressions,
    tune,
)
from fashioncs.retrieval.generations import (
    Generation,
    UntunedGeneration,
    generation_1,
)
from fashioncs.retrieval.search import RankLists, Signals

PASSING = {
    "kb_recall5": 0.95,
    "kb_mrr": 0.8,
    "kb_ndcg10": 0.8,
    "product_recall5": 0.9,
    "hard_negative_evidence_recall5": 0.9,
    "hard_negative_wrong": 0.05,
    "off_topic_wrong": 0.0,
    "product_off_topic_wrong": 0.0,
    "false_abstain": 0.0,
}


def _metrics(**overrides: dict[str, float]) -> dict[str, Any]:
    """Passing metrics for every variant, with per-variant overrides."""
    variants = {}
    for variant in ALL_VARIANTS:
        values = {**PASSING, **overrides.get(variant, {})}
        variants[variant] = {k: {"mean": v} for k, v in values.items()}
    return {"variants": variants}


def test_passing_metrics_pass_the_gate() -> None:
    assert gate(_metrics()) == []


def test_a_gap_exactly_at_the_limit_passes() -> None:
    metrics = _metrics(accented={"kb_recall5": 1.0}, no_accent={"kb_recall5": 0.95})
    assert gate(metrics) == []  # 1.0 - 0.95 is 0.050000000000000044 in floats


def test_each_variant_is_held_to_the_budgets() -> None:
    metrics = _metrics(no_accent={"hard_negative_wrong": 0.2})
    assert gate(metrics) == ["no_accent.hard_negative_wrong"]


def test_english_is_reported_but_not_gated() -> None:
    assert gate(_metrics(english={"kb_recall5": 0.1})) == []


def test_an_error_rate_that_rises_is_a_regression() -> None:
    baseline = _metrics()
    worse = _metrics(accented={"product_off_topic_wrong": 0.05})
    assert regressions(worse, baseline) == [
        "accented.product_off_topic_wrong: 0.0000 -> 0.0500"
    ]


def test_an_error_rate_that_falls_is_not_a_regression() -> None:
    baseline = _metrics(accented={"product_off_topic_wrong": 0.05})
    assert regressions(_metrics(), baseline) == []


def test_recall_that_falls_past_the_tolerance_is_a_regression() -> None:
    assert regressions(_metrics(typo={"kb_mrr": 0.79}), _metrics()) == [
        "typo.kb_mrr: 0.8000 -> 0.7900"
    ]
    assert regressions(_metrics(typo={"kb_mrr": 0.795}), _metrics()) == []


def _record(i: int, variant: str, kind: str, dense: float) -> Record:
    return Record(
        query_id=f"q{i}",
        group=f"g{i}",
        kind=kind,
        subtype=None,
        variant=variant,
        route="product",
        mode="accented",
        evidence=("PRD-X",) if kind == "product" else (),
        lists=RankLists((), (), (), ()),
        signals=Signals(dense, 0.0, 0.0),
        ranked=("PRD-X",),
    )


def test_tuning_meets_the_budget_of_the_worst_variant() -> None:
    # Pooled, 3 of 80 off-topic answers at 0.75 fit the 4-of-80 budget; within
    # no_accent they are 3 of 40, over it. The thresholds must rule them out.
    records = [_record(i, "accented", "product", 0.8) for i in range(40)]
    records += [_record(i, "no_accent", "product", 0.8) for i in range(40)]
    records += [_record(100 + i, "accented", "off_topic", 0.2) for i in range(40)]
    records += [_record(200 + i, "no_accent", "off_topic", 0.2) for i in range(37)]
    records += [_record(300 + i, "no_accent", "off_topic", 0.75) for i in range(3)]

    chosen, report = tune(records)

    assert report["product"]["feasible"]
    assert chosen["product"].dense_answer > 0.75


def test_the_shipped_generation_is_fully_tuned() -> None:
    generation_1().require_tuned()


def test_an_untuned_generation_fails_before_serving() -> None:
    untuned = replace(generation_1(), thresholds={}, fusion={})
    assert isinstance(untuned, Generation)
    with pytest.raises(UntunedGeneration, match="eval tune"):
        untuned.require_tuned()
    with pytest.raises(UntunedGeneration):
        untuned.fusion_for("product", "accented")


def _item(**changes: Any) -> GoldenItem:
    base = GoldenItem(
        query_id="pa-001",
        group_id="g1",
        family="returns",
        kind=Kind.ANSWERABLE,
        subtype=None,
        query="trả hàng trong mấy ngày",
        english="how many days to return",
        as_of=date(2026, 11, 1),
        action=Action.ANSWER,
        evidence=("RET-1.1",),
        filters=None,
        revisions={"RET-1.1": 2},
        split="test",
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    "change",
    [
        {"english": "return window"},
        {"as_of": date(2026, 9, 1)},
        {"group_id": "g2"},
        {"revisions": {"RET-1.1": 1}},
    ],
)
def test_the_checksum_covers_every_field(change: dict[str, Any]) -> None:
    before = GoldenSet((_item(),), ()).checksum("test")
    after = GoldenSet((_item(**change),), ()).checksum("test")
    assert before != after
