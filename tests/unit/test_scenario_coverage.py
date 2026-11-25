"""Every journey and exception-matrix row is checked somewhere, or named a gap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fashioncs.config import PROJECT_ROOT
from fashioncs.data.generate import generate
from fashioncs.eval.families import load_families
from fashioncs.eval.scenarios import load_scenarios
from fashioncs.knowledge.sources import load_knowledge

COVERAGE = PROJECT_ROOT / "eval" / "coverage.yaml"
PLAN_DIR = PROJECT_ROOT / "plans" / "261119-k7q2-fashion-cs-chatbot"
STRANGER_PSID = "1111111111111111"  # the Scenario default: no customer record
MIN_SCENARIOS = 20  # a stray filter or a lost directory must not shrink Tier 1
MATRIX_ROWS = range(1, 31)  # phase-05-guardrails-exceptions.md, Exception matrix
JOURNEYS = {
    "product",
    "order_capture",
    "stock",
    "size",
    "shipping",
    "policy",
    "order_status",
    "return",
    "complaint",
    "smalltalk",
}


def _coverage() -> dict[str, Any]:
    raw = yaml.safe_load(COVERAGE.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def _test_exists(ref: str) -> bool:
    path, _, name = ref.partition("::")
    file = PROJECT_ROOT / Path(path)
    if not file.is_file() or not name:
        return False
    text = file.read_text(encoding="utf-8")
    return f"def {name}(" in text


def test_every_matrix_row_is_covered_or_named_a_gap() -> None:
    rows = _coverage()["rows"]

    assert sorted(rows) == list(MATRIX_ROWS)
    for number, row in rows.items():
        checked = row.get("scenarios") or row.get("tests")
        assert bool(checked) != bool(row.get("gap")), f"row {number}"


def test_every_reference_exists() -> None:
    coverage = _coverage()
    ids = {s.id for s in load_scenarios(PROJECT_ROOT / "eval" / "scenarios")}
    named = [i for ids_ in coverage["journeys"].values() for i in ids_]
    named += [i for row in coverage["rows"].values() for i in row.get("scenarios", [])]
    tests = [t for row in coverage["rows"].values() for t in row.get("tests", [])]

    assert sorted(set(named) - ids) == []
    assert [t for t in tests if not _test_exists(t)] == []


def test_every_journey_has_a_scenario_of_its_own_journey() -> None:
    journeys = _coverage()["journeys"]
    scenarios = {
        s.id: s.journey for s in load_scenarios(PROJECT_ROOT / "eval" / "scenarios")
    }

    assert set(journeys) == JOURNEYS
    for journey, ids in journeys.items():
        assert ids, journey
        assert {scenarios[i] for i in ids} == {journey}


def test_a_reference_to_a_missing_test_is_caught() -> None:
    assert not _test_exists("tests/unit/test_scenario_coverage.py::test_no_such_test")
    assert _test_exists(
        "tests/unit/test_scenario_coverage.py::test_every_reference_exists"
    )


def test_every_caller_is_a_synthetic_customer_or_the_stranger() -> None:
    world = generate(load_knowledge(PROJECT_ROOT / "knowledge"))
    psids = {c["messenger_psid"] for c in world.tables["customers"]}
    callers = {
        s.caller_psid for s in load_scenarios(PROJECT_ROOT / "eval" / "scenarios")
    }

    assert STRANGER_PSID not in psids
    assert callers - psids - {STRANGER_PSID} == set()


def test_the_scenario_set_is_not_empty_and_has_its_must_fail_cases() -> None:
    scenarios = load_scenarios(PROJECT_ROOT / "eval" / "scenarios")

    assert len(scenarios) >= MIN_SCENARIOS
    assert any(s.must_fail for s in scenarios)
    covered = {
        i for row in _coverage()["rows"].values() for i in row.get("scenarios", [])
    }
    assert not {s.id for s in scenarios if s.must_fail} & covered  # never coverage


def test_every_gold_basis_exists_in_its_source() -> None:
    knowledge = load_knowledge(PROJECT_ROOT / "knowledge")
    tables = generate(knowledge).tables
    sources = {
        "policy": {c.clause_id for r in knowledge.policies for c in r.clauses},
        "order": {o["order_id"] for o in tables["orders"]},
        "catalog": {v["sku"] for v in tables["variants"]}
        | {s["style_code"] for s in tables["styles"]},
        "size_rule": {r["rule_id"] for r in tables["size_fit_rules"]},
        "customer": {c["messenger_psid"] for c in tables["customers"]},
        "matrix": {str(n) for n in MATRIX_ROWS},
        "plan": {p.stem for p in PLAN_DIR.glob("phase-*.md")},
    }
    golds = [
        (s.id, s.gold) for s in load_scenarios(PROJECT_ROOT / "eval" / "scenarios")
    ]
    golds += [(f.id, f.gold) for f in load_families(PROJECT_ROOT / "eval" / "families")]
    missing = [
        (sid, item)
        for sid, gold in golds
        for item in gold.basis
        if item.split(":", 1)[1] not in sources[item.split(":", 1)[0]]
    ]

    assert all(sources.values())
    assert missing == []
