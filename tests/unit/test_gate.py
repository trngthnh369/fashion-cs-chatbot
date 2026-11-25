"""The Tier 3 regression gate (Phase 7.4): the plan's tolerances, one place."""

from __future__ import annotations

from typing import Any

import pytest

from fashioncs.eval.gate import GateError, compare


def _metrics(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "tier": "2",
        "scenarios": 200,
        "families": 60,
        "pass_rate": 0.90,
        "capture_rate": 0.92,
        "resolution_rate": 0.75,
        "handoff_correctness": 1.0,
        "journey_rates": {"policy": 1.0, "order_capture": 0.80},
        "journey_families": {"policy": 40, "order_capture": 40},
        "excluded_share": 0.0,
        "correctness_violations": 0,
        "wrong_sku": 0,
        "leaks": 0,
        "applicability_accepted": 0,
        "self_checks_ok": True,
        "latency_p95_s": 6.0,
        "cost_avg_usd": 0.008,
    }
    return base | changes


def test_an_unchanged_run_passes() -> None:
    result = compare(_metrics(), _metrics())

    assert result.ok
    assert result.not_measured == ()


@pytest.mark.parametrize(
    "key", ["correctness_violations", "wrong_sku", "leaks", "applicability_accepted"]
)
def test_one_violation_fails_whatever_the_baseline(key: str) -> None:
    result = compare(_metrics(**{key: 1}), _metrics(**{key: 1}))

    assert [b.split(":")[0] for b in result.blocking] == [key]


def test_a_rate_may_drop_three_points_and_no_more() -> None:
    assert compare(_metrics(), _metrics(pass_rate=0.87)).ok
    assert not compare(_metrics(), _metrics(pass_rate=0.869)).ok


def test_a_journey_rate_drop_or_a_lost_journey_fails() -> None:
    dropped = _metrics(journey_rates={"policy": 0.5, "order_capture": 0.80})
    lost = _metrics(journey_rates={"order_capture": 0.80})

    assert compare(_metrics(), dropped).blocking[0].startswith("journey:policy")
    assert compare(_metrics(), lost).blocking == (
        "journey:policy: missing from the run",
    )


def test_latency_and_cost_may_grow_ten_percent() -> None:
    assert compare(_metrics(), _metrics(latency_p95_s=6.6)).ok
    assert not compare(_metrics(), _metrics(cost_avg_usd=0.0089)).ok


def test_an_unmeasured_latency_is_reported_never_passed() -> None:
    result = compare(
        _metrics(tier="1", latency_p95_s=None, cost_avg_usd=None),
        _metrics(tier="1", latency_p95_s=None, cost_avg_usd=None),
    )

    assert result.ok
    assert result.not_measured == ("latency_p95_s", "cost_avg_usd")


def test_tiers_are_never_compared_across() -> None:
    with pytest.raises(GateError, match="tier 2, run is tier 1"):
        compare(_metrics(), _metrics(tier="1"))


def test_a_grader_self_check_that_passed_fails_the_gate() -> None:
    assert not compare(_metrics(), _metrics(self_checks_ok=False)).ok


def test_a_latency_the_baseline_measured_and_the_run_lost_fails() -> None:
    result = compare(_metrics(), _metrics(latency_p95_s=None))

    assert result.blocking == (
        "latency_p95_s: measured in the baseline, missing from the run",
    )


@pytest.mark.parametrize(("key", "value"), [("scenarios", 150), ("families", 59)])
def test_a_run_that_covers_less_than_the_baseline_fails(key: str, value: int) -> None:
    result = compare(_metrics(), _metrics(**{key: value}))

    assert [b.split(":")[0] for b in result.blocking] == [key]


def test_an_empty_run_never_passes() -> None:
    empty = _metrics(scenarios=0, families=0, pass_rate=0.0, journey_rates={})

    assert not compare(empty, empty).ok


@pytest.mark.parametrize("broken", [{"leaks": None}, {"leaks": "0"}, {"leaks": True}])
def test_a_metric_that_is_not_a_number_is_refused(broken: dict[str, Any]) -> None:
    with pytest.raises(GateError, match="not a number"):
        compare(_metrics(), _metrics(**broken))


def test_a_missing_metric_is_refused_never_passed() -> None:
    run = _metrics()
    del run["wrong_sku"]

    with pytest.raises(GateError, match="run has no wrong_sku"):
        compare(_metrics(), run)


def test_a_targets_rate_the_run_lost_fails_and_one_neither_has_is_skipped() -> None:
    lost = compare(_metrics(), _metrics(capture_rate=None))
    neither = compare(_metrics(capture_rate=None), _metrics(capture_rate=None))

    assert lost.blocking == ("capture_rate: missing from the run",)
    assert neither.ok


def test_a_one_family_flip_in_a_small_journey_is_indicative_but_overall_blocks() -> (
    None
):
    # Coordinator decision on s46: a group under 40 families is indicative only.
    small = {"journey_families": {"policy": 40, "order_capture": 3}}
    baseline = _metrics(**small)
    flipped = _metrics(journey_rates={"policy": 1.0, "order_capture": 0.40}, **small)
    overall = _metrics(pass_rate=0.80, **small)

    result = compare(baseline, flipped)
    assert result.ok
    assert result.indicative[0].startswith("journey:order_capture")
    assert "3 families, indicative" in result.indicative[0]
    assert not compare(baseline, overall).ok
    assert compare(baseline, overall).blocking[0].startswith("pass_rate")


def test_a_small_group_still_blocks_on_a_zero_tolerance_count() -> None:
    small = {"journey_families": {"policy": 2, "order_capture": 3}}

    assert not compare(_metrics(**small), _metrics(leaks=1, **small)).ok


def test_a_group_blocks_only_when_both_runs_have_forty_families() -> None:
    dropped = {"journey_rates": {"policy": 0.5, "order_capture": 0.80}}
    shrunk = {"journey_families": {"policy": 39, "order_capture": 40}}

    assert not compare(_metrics(), _metrics(**dropped)).ok
    assert compare(_metrics(), _metrics(**dropped, **shrunk)).ok


def test_six_percent_left_out_blocks_and_five_passes() -> None:
    # Pre-registered on s47: at most 5% aborted or not exercised (a baseline
    # at 4%, so only the 5% cap decides, not the 3-point rise).
    base = _metrics(excluded_share=0.04)
    assert compare(base, _metrics(excluded_share=0.05)).ok
    blocked = compare(base, _metrics(excluded_share=0.06))

    assert [b.split(":")[0] for b in blocked.blocking] == ["excluded_share"]


def test_the_left_out_share_may_not_rise_three_points_over_the_baseline() -> None:
    base = _metrics(excluded_share=0.01)

    assert compare(base, _metrics(excluded_share=0.04)).ok
    assert not compare(base, _metrics(excluded_share=0.045)).ok
