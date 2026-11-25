"""The Tier 3 gate fails on injected renderer regressions (Phase 7.4 success
criterion), shown on Tier 1 runs: the same scenarios, clean as the baseline,
then with a template that states a fact outside its claim, and with a template
that drops a policy exception's text."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pytest

from fashioncs.config import PROJECT_ROOT
from fashioncs.engine import render, service_claims
from fashioncs.engine.render import PolicyClaim
from fashioncs.engine.service_claims import Phrase
from fashioncs.eval.applicability_eval import measure
from fashioncs.eval.gate import compare
from fashioncs.eval.report import Report, ScenarioRecord
from fashioncs.eval.scenario_run import EvalWorld, run_scenario
from fashioncs.eval.scenarios import load_scenarios

pytestmark = pytest.mark.integration

# The journeys the two injections reach: greetings and policy answers.
SUBSET = [
    s
    for s in load_scenarios(PROJECT_ROOT / "eval" / "scenarios")
    if s.journey in {"policy", "smalltalk"} and not s.must_fail
]


async def _metrics(world: EvalWorld) -> dict[str, object]:
    records = tuple([ScenarioRecord.of(await run_scenario(world, s)) for s in SUBSET])
    report = Report(
        made=date(2026, 11, 25),
        revision="test",
        plan_revision="test",
        records=records,
        applicability=measure(world.knowledge),
        gaps=(),
        value_kinds=(),
    )
    return report.metrics()


def _chatty(original: Callable[..., str]) -> Callable[..., str]:
    def phrase(p: Phrase, reg: object, language: str) -> str:
        return original(p, reg, language) + " Đơn từ 500.000đ được miễn phí giao."

    return phrase


def _no_exception_text(original: Callable[..., str]) -> Callable[..., str]:
    def policy(claim: PolicyClaim, language: str) -> str:
        if claim.clause_id == "RET-2.1":
            return original(claim, language)
        return f"xem thêm mục {claim.clause_id}"

    return policy


async def test_the_gate_fails_on_a_template_that_states_a_fact(
    world: EvalWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = await _metrics(world)
    assert compare(baseline, baseline).ok, compare(baseline, baseline)

    chatty = _chatty(service_claims.phrase_sentence)
    monkeypatch.setattr(service_claims, "phrase_sentence", chatty)
    result = compare(baseline, await _metrics(world))

    assert any(b.startswith("leaks:") for b in result.blocking), result
    # Under 40 families the journey drop is indicative (s46); the overall blocks.
    assert any(b.startswith("pass_rate:") for b in result.blocking), result
    assert any(i.startswith("journey:smalltalk") for i in result.indicative), result


async def test_the_gate_fails_on_a_template_that_drops_a_policy_exception(
    world: EvalWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = await _metrics(world)

    monkeypatch.setattr(render, "_policy", _no_exception_text(render._policy))
    result = compare(baseline, await _metrics(world))

    assert any(b.startswith("correctness_violations:") for b in result.blocking)
    assert any(b.startswith("pass_rate:") for b in result.blocking), result
    assert any(i.startswith("journey:policy") for i in result.indicative), result
