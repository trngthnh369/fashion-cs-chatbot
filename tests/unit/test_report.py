"""The evaluation report and the error digest (Phase 7.4), on synthetic records."""

from __future__ import annotations

import json
from datetime import date

from fashioncs.config import PROJECT_ROOT
from fashioncs.eval.applicability_eval import measure
from fashioncs.eval.digest import category, digest, lines
from fashioncs.eval.graders import Failure, ShopState, Verdict
from fashioncs.eval.known_gaps import load_known_gaps
from fashioncs.eval.labels import TIER1_LABEL
from fashioncs.eval.report import (
    MIN_FAMILIES,
    NOT_MEASURED,
    Report,
    ScenarioRecord,
    by_scenario,
    by_turn_type,
    dump,
    style_bucket,
)
from fashioncs.eval.scenario_run import ScenarioResult
from fashioncs.eval.scenarios import Scenario, WritingStyle
from fashioncs.knowledge.sources import load_knowledge

KB = load_knowledge(PROJECT_ROOT / "knowledge")
GAPS = tuple(load_known_gaps(PROJECT_ROOT / "eval" / "known_gaps.yaml").values())


def _record(
    id_: str,
    family: str,
    journey: str = "policy",
    failures: tuple[tuple[str, int | None, str], ...] = (),
    must_fail: tuple[str, ...] = (),
) -> ScenarioRecord:
    return ScenarioRecord(
        id=id_,
        family=family,
        journey=journey,
        style="plain",
        must_fail=must_fail,
        failures=failures,
        turns=((1, "policy_faq"), (2, "policy_faq")),
        checked=(("policy", 1),),
    )


RECORDS = (
    _record("a", "fam-a"),
    _record("b", "fam-a", failures=(("expect:sale", 2, ""),)),
    _record("c", "fam-c", journey="return"),
    _record("d", "fam-d", "return", (("leak:amount", 1, "Phrase (segment 1)"),)),
    _record("wrong", "must", must_fail=("expect:x",), failures=(("expect:x", 1, ""),)),
)


def _report(records: tuple[ScenarioRecord, ...] = RECORDS) -> Report:
    return Report(
        made=date(2026, 11, 25),
        revision="abc1234",
        plan_revision="def5678",
        records=records,
        applicability=measure(KB),
        gaps=GAPS,
        value_kinds=("policy", "price"),
    )


def test_must_fail_scenarios_stay_out_of_every_rate() -> None:
    m = _report().metrics()

    assert m["scenarios"] == 4
    assert m["pass_rate"] == 0.5
    assert m["self_checks_ok"] is True
    assert m["leaks"] == 1
    assert m["correctness_violations"] == 0


def test_groups_count_families_and_are_indicative_under_forty() -> None:
    (policy, ret) = by_scenario(_report().graded, lambda r: r.journey)

    assert (policy.name, policy.families, policy.count) == ("policy", 1, 2)
    assert policy.passed == 1
    assert (ret.families, ret.count) == (2, 2)
    assert policy.indicative
    assert MIN_FAMILIES == 40
    assert 0.0 <= ret.low <= ret.rate <= ret.high <= 1.0


def test_a_turn_fails_only_when_a_failure_names_it() -> None:
    (group,) = by_turn_type(_report().graded)

    assert (group.name, group.count, group.passed) == ("policy_faq", 8, 6)


def test_the_style_bucket_names_the_knobs_on() -> None:
    assert style_bucket(WritingStyle()) == "plain"
    assert style_bucket(WritingStyle(no_accent_p=0.5, typo_p=0.1)) == "no_accent+typo"


def test_the_report_carries_the_label_gaps_bound_and_unmeasured() -> None:
    text = _report().markdown()

    assert TIER1_LABEL in text
    assert "typo.kb_mrr" in text
    assert "not demonstrable with this corpus" in text
    assert all(item in text for item in NOT_MEASURED)
    assert "Kinds never reached by a graded scenario: price" in text
    assert "passed" not in text.split("## Applicability check")[1].split("##")[0]


def test_the_json_holds_ids_and_counts_never_reply_text() -> None:
    data = json.loads(dump(_report()))

    assert data["metrics"]["latency_p95_s"] is None
    assert set(data["records"][0]) == {
        "id",
        "family",
        "journey",
        "style",
        "must_fail",
        "failures",
        "turns",
        "checked",
        "target",
        "run",
        "unexercised",
        "aborted",
        "degraded",
        "cost_usd",
    }
    assert [ScenarioRecord.from_json(r) for r in data["records"]] == list(RECORDS)


# --- the digest ----------------------------------------------------------------------


def test_failures_group_by_category() -> None:
    assert category("leak:amount") == "leak:amount"
    assert category("expect:sale-exclusion") == "expect"
    assert category("fact:price") == "fact:price"


def test_the_digest_proposes_per_group_and_flags_a_broken_self_check() -> None:
    broken = _record("wrong", "must", must_fail=("expect:x",))
    entries = digest((*RECORDS[:4], broken))

    by = {e.category: e for e in entries}
    assert set(by) == {"expect", "leak:amount", "self_check"}
    assert "lexicon entry" in by["leak:amount"].proposal
    assert by["leak:amount"].where == ("Phrase",)
    assert "family fam-a" in by["expect"].proposal
    assert by["expect"].where == ("policy_faq",)
    assert "fix the graders" in by["self_check"].proposal
    assert lines(digest(RECORDS[:1])) == ["digest: no failures"]


def test_a_record_keeps_only_segment_type_details() -> None:
    scenario = Scenario.model_validate(
        {
            "id": "status-x",
            "family_id": "status-x",
            "journey": "order_status",
            "goal": "g",
            "opening_message": "Đơn LS-90003 tới đâu rồi",
            "max_turns": 1,
            "customer": [{"text": "Đơn LS-90003 tới đâu rồi"}],
            "gold": {
                "basis": ["matrix:20"],
                "expectations": [{"id": "e", "when": {}, "then": {"kind": "silent"}}],
            },
        }
    )
    failures = (
        Failure("expect:e", 1, "did: claim:order:LS-90003"),
        Failure("fact:order", 1, "status shipped != delivered"),
        Failure("leak:amount", 1, "Phrase (segment 1)"),
    )
    result = ScenarioResult(
        scenario, "c1", (), ShopState((), ()), Verdict(scenario.id, failures)
    )

    record = ScenarioRecord.of(result)

    assert record.failures == (
        ("expect:e", 1, ""),
        ("fact:order", 1, ""),
        ("leak:amount", 1, "Phrase (segment 1)"),
    )
    assert "LS-90003" not in json.dumps(record.to_json())


def test_two_reports_of_the_same_records_are_identical() -> None:
    assert dump(_report()) == dump(_report())


def test_an_order_capture_counts_for_capture_not_for_handoffs() -> None:
    from fashioncs.eval.report import target_of
    from fashioncs.eval.scenarios import Gold

    gold = Gold.model_validate(
        {
            "basis": ["catalog:OT007-BLK-M"],
            "expectations": [
                {
                    "id": "e",
                    "when": {},
                    "then": {"kind": "ask", "type": "order_details"},
                }
            ],
            "outcome": {"drafts": [], "handoffs": ["draft_order"]},
        }
    )

    assert target_of(gold, "order_capture") == "capture"
    assert target_of(gold, "complaint") == "must_handoff"


def test_aborted_and_unexercised_runs_leave_every_rate_but_are_counted() -> None:
    from dataclasses import replace

    from fashioncs.eval.report import record_metrics
    from fashioncs.eval.simulator import NOT_EXERCISED

    records = (
        _record("a", "fam-a"),
        replace(_record("b", "fam-b"), aborted="simulator:refused"),
        replace(_record("c", "fam-c"), aborted=NOT_EXERCISED),
    )
    m = record_metrics(records)

    assert (m["runs"], m["scenarios"], m["families"]) == (1, 1, 1)
    assert (m["aborted"], m["not_exercised"]) == (1, 1)
    assert m["pass_rate"] == 1.0


def test_the_left_out_share_counts_aborted_and_not_exercised_runs() -> None:
    from dataclasses import replace

    from fashioncs.eval.report import record_metrics
    from fashioncs.eval.simulator import NOT_EXERCISED

    runs = [_record(f"r{n}", f"fam-{n}") for n in range(18)]
    runs += [
        replace(_record("x", "fam-x"), aborted="simulator:refused"),
        replace(_record("y", "fam-y"), aborted=NOT_EXERCISED),
    ]
    must_fail = _record("m", "must", must_fail=("expect:x",))

    assert record_metrics((*runs, must_fail))["excluded_share"] == 0.1
    assert record_metrics(())["excluded_share"] == 0.0
