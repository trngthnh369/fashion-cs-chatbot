"""Example-based tests for sizing, eligibility, snapshots, cities and pairing."""

from __future__ import annotations

from datetime import date

import pytest

from fashioncs.domain.eligibility import (
    Evaluation,
    Result,
    evaluate,
    return_eligibility,
)
from fashioncs.domain.geo import canonical_city
from fashioncs.domain.pairing import ColorMatch, color_match, genders_match
from fashioncs.domain.shipping import Method, ShippingRule
from fashioncs.domain.sizing import (
    Confidence,
    FitBand,
    FitPref,
    NeedsMoreInfo,
    SizeAdvice,
    SizeReason,
    recommend,
)
from fashioncs.knowledge.normalize import fold
from fashioncs.knowledge.snapshot import PolicyContext, snapshot_at
from fashioncs.knowledge.sources import Comparison, Decision, KnowledgeBase, Outcome

MEN_TOP = [
    FitBand("S", 155, 167, 45, 57),
    FitBand("M", 163, 173, 55, 66),
    FitBand("L", 168, 178, 64, 75),
    FitBand("XL", 172, 188, 73, 90),
]
CITIES = {"Hà Nội", "TP. Hồ Chí Minh", "Đà Nẵng"}


# --- sizing -------------------------------------------------------------------------


def test_agreeing_signals_give_a_confident_size() -> None:
    result = recommend(MEN_TOP, height_cm=160, weight_kg=50)

    assert result == SizeAdvice(
        "S", Confidence.HIGH, ("M",), SizeReason.ALL_SIGNALS_AGREE
    )


def test_one_signal_asks_for_the_missing_ones() -> None:
    assert recommend(MEN_TOP, height_cm=170) == NeedsMoreInfo(
        ("weight_kg", "usual_size")
    )


def test_a_usual_size_outside_the_line_does_not_count() -> None:
    result = recommend(MEN_TOP, height_cm=170, usual_size="32")

    assert isinstance(result, NeedsMoreInfo)


@pytest.mark.parametrize(
    ("pref", "size"), [(FitPref.SNUG, "M"), (FitPref.LOOSE, "L"), (None, "M")]
)
def test_fit_preference_breaks_ties_between_sizes(
    pref: FitPref | None, size: str
) -> None:
    # 170 cm / 65 kg sits in both the M and L bands; M is nearer both centres.
    result = recommend(MEN_TOP, height_cm=170, weight_kg=65, fit_pref=pref)

    assert isinstance(result, SizeAdvice)
    assert result.size == size
    assert result.reason is SizeReason.BETWEEN_SIZES


def test_disagreeing_signals_lower_confidence() -> None:
    result = recommend(MEN_TOP, height_cm=158, weight_kg=85)

    assert isinstance(result, SizeAdvice)
    assert result.confidence is Confidence.LOW
    assert result.reason is SizeReason.SIGNALS_DISAGREE


def test_outside_every_band_returns_the_nearest_with_low_confidence() -> None:
    result = recommend(MEN_TOP, height_cm=199, weight_kg=110)

    assert result == SizeAdvice("XL", Confidence.LOW, ("L",), SizeReason.OUTSIDE_CHART)


def test_one_size_needs_no_signals() -> None:
    result = recommend([FitBand("F", 0, 0, 0, 0)])

    assert result == SizeAdvice("F", Confidence.HIGH, (), SizeReason.ONE_SIZE)


def test_no_bands_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="no fit bands"):
        recommend([])


# --- decision evaluation ------------------------------------------------------------


def _decision(*outcomes: Outcome) -> Decision:
    return Decision.model_validate(
        {
            "conditions": [{"name": "days", "source": "fact"}],
            "outcomes": [o.model_dump() for o in outcomes],
            "conditional_vi": "x",
            "conditional_en": "x",
        }
    )


WINDOW = _decision(
    Outcome(
        result="eligible", when=(Comparison(cond="days", op="le", param="window"),)
    ),
    Outcome(
        result="ineligible",
        reason_code="late",
        when=(Comparison(cond="days", op="gt", param="window"),),
    ),
)


@pytest.mark.parametrize(
    ("days", "expected"),
    [(15, Evaluation(Result.ELIGIBLE)), (16, Evaluation(Result.INELIGIBLE, "late"))],
)
def test_first_matching_outcome_wins(days: int, expected: Evaluation) -> None:
    assert evaluate(WINDOW, {"days": days}, {"window": 15}) == expected


def test_an_unbound_condition_is_reported_not_guessed() -> None:
    assert evaluate(WINDOW, {}, {"window": 15}) == Evaluation(None, missing=("days",))


def test_no_matching_outcome_returns_no_result() -> None:
    only_late = _decision(
        Outcome(result="ineligible", when=(Comparison(cond="days", op="gt", value=1),))
    )

    assert evaluate(only_late, {"days": 0}, {}) == Evaluation(None)


@pytest.mark.parametrize("op", ["lt", "ge"])
def test_ordering_a_boolean_is_rejected(op: str) -> None:
    decision = _decision(
        Outcome(result="eligible", when=(Comparison(cond="days", op=op, value=1),))  # type: ignore[arg-type]
    )

    with pytest.raises(TypeError):
        evaluate(decision, {"days": True}, {})


def _facts(**overrides: object) -> dict[str, object]:
    facts: dict[str, object] = {
        "delivered": True,
        "days_since_window_start": 3,
        "sale_item": False,
        "used": False,
        "tags_attached": True,
        "has_defect": False,
        "wrong_item": False,
    }
    facts.update(overrides)
    return facts


@pytest.mark.parametrize(
    ("revision", "overrides", "clause_id", "reason"),
    [
        (2, {}, None, None),
        (2, {"delivered": False}, "RET-2.1", "not_delivered"),
        (2, {"days_since_window_start": 16}, "RET-2.1", "window_expired"),
        (1, {"days_since_window_start": 16}, None, None),
        (2, {"used": True}, "RET-2.2", "item_used"),
        (2, {"used": True, "has_defect": True}, None, None),
        (2, {"sale_item": True}, "RET-2.4", "sale_item"),
        (2, {"sale_item": True, "has_defect": True}, None, None),
        (1, {"sale_item": True}, None, None),
    ],
)
def test_return_eligibility_follows_the_order_revision(
    knowledge: KnowledgeBase,
    revision: int,
    overrides: dict[str, object],
    clause_id: str | None,
    reason: str | None,
) -> None:
    rev = knowledge.revisions("returns")[revision - 1]

    decision = return_eligibility(rev, _facts(**overrides))  # type: ignore[arg-type]

    assert (decision.eligible, decision.clause_id, decision.reason_code) == (
        clause_id is None,
        clause_id,
        reason,
    )


def test_missing_item_condition_is_reported(knowledge: KnowledgeBase) -> None:
    facts = _facts()
    del facts["used"]

    decision = return_eligibility(knowledge.revisions("returns")[1], facts)  # type: ignore[arg-type]

    assert decision.missing == ("used",)


# --- snapshots ----------------------------------------------------------------------


def test_snapshot_id_depends_on_revisions_not_on_the_date(
    knowledge: KnowledgeBase,
) -> None:
    a = snapshot_at(knowledge, date(2026, 11, 1))
    b = snapshot_at(knowledge, date(2026, 11, 20))
    before = snapshot_at(knowledge, date(2026, 9, 30))

    assert a.snapshot_id == b.snapshot_id
    assert before.snapshot_id != a.snapshot_id
    assert before.revision("returns").revision == 1
    assert a.revision("returns").revision == 2
    assert before.effective_to == date(2026, 10, 1)


def test_snapshot_lookups(knowledge: KnowledgeBase) -> None:
    snapshot = snapshot_at(knowledge, date(2026, 11, 20))

    assert snapshot.params("shipping")["free_shipping_threshold_vnd"] == 500_000
    found = snapshot.clause("RET-2.4")
    assert found is not None
    assert found[0].doc_id == "returns"
    assert snapshot.clause("NOPE-1") is None
    with pytest.raises(LookupError):
        snapshot.revision("nope")


def test_order_subjects_use_the_placement_date(knowledge: KnowledgeBase) -> None:
    context = PolicyContext.for_order(knowledge, "LS-90001", date(2026, 9, 30))

    assert context.subject == "order:LS-90001"
    assert context.as_of == date(2026, 9, 30)
    assert context.snapshot.revision("returns").revision == 1


# --- text, cities, pairing, shipping rules -------------------------------------------


@pytest.mark.parametrize(
    ("typed", "city"),
    [
        ("Hà Nội", "Hà Nội"),
        ("ha noi", "Hà Nội"),
        ("HN", "Hà Nội"),
        ("tp hcm", "TP. Hồ Chí Minh"),
        ("Sài Gòn", "TP. Hồ Chí Minh"),
        ("da nang", "Đà Nẵng"),
        ("Cần Thơ", None),
    ],
)
def test_city_aliases_resolve_to_authored_names(typed: str, city: str | None) -> None:
    assert canonical_city(typed, CITIES) == city


def test_an_alias_never_resolves_to_an_unknown_city() -> None:
    assert canonical_city("hn", {"Đà Nẵng"}) is None


def test_fold_strips_accents_and_punctuation() -> None:
    assert fold("TP. Hồ Chí Minh, Đường Lá!") == "tp ho chi minh duong la"


@pytest.mark.parametrize(
    ("anchor", "candidate", "expected"),
    [
        ("ROS", "ROS", ColorMatch.SAME),
        ("ROS", "BLK", ColorMatch.NEUTRAL),
        ("OLV", "ROS", None),
    ],
)
def test_colour_pairing(
    anchor: str, candidate: str, expected: ColorMatch | None
) -> None:
    assert color_match(anchor, candidate) is expected


def test_unisex_pairs_with_either_gender() -> None:
    assert genders_match("men", "unisex")
    assert not genders_match("men", "women")


def test_shipping_rule_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="negative"):
        ShippingRule("R", "*", Method.STANDARD, -1, 1, 2)
    with pytest.raises(ValueError, match="lead time"):
        ShippingRule("R", "*", Method.STANDARD, 1, 3, 2)
