"""Tier 1 scenarios: scripted chats through the real turn runner, graded.

Every scenario in ``eval/scenarios`` runs on a cleared, seeded ``fashioncs_test``
(``seeded_engine``: no bot data from an earlier test, no order-scoped limit
carried over). A scenario with ``must_fail`` is a deliberate wrong one: the
graders must report exactly those failures, so no grader passes by accident.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.data.dataset import Dataset
from fashioncs.db.engine import create_session_factory
from fashioncs.eval.oracle.claims import VALUE_KINDS
from fashioncs.eval.oracle.facts import Oracle
from fashioncs.eval.scenario_run import (
    EvalWorld,
    ScenarioResult,
    StaffActionFailed,
    run_scenario,
)
from fashioncs.eval.scenarios import Scenario, load_scenarios
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.sources import KnowledgeBase

pytestmark = pytest.mark.integration

SCENARIOS = load_scenarios(PROJECT_ROOT / "eval" / "scenarios")
BY_ID = {s.id: s for s in SCENARIOS}
# For each kind of rendered value, a scenario whose replies the oracle checks for it.
REACHES = {
    "price": "product-price-quilted-jacket-m",
    "policy": "policy-return-window",
    "stock": "stock-quilted-jacket-m",
    "size": "size-advice-with-measures",
    "order": "status-owner-sees-status",
    "draft": "capture-confirm-plain-yes",
    "return": "return-window-expired",
}
# Kinds no scenario reaches yet, and why (reported, never silent).
VALUE_GAPS = {
    "variant_out": "no scenario orders an out-of-stock variant (row 1 is a unit test)",
}


@pytest.fixture
def world(
    seeded_engine: AsyncEngine,
    settings: Settings,
    knowledge: KnowledgeBase,
    dataset: Dataset,
) -> EvalWorld:
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    sessions = create_session_factory(seeded_engine)
    oracle = Oracle(dataset.tables, knowledge, settings.stock_low_max)
    return EvalWorld(settings, sessions, knowledge, dataset, teencode, oracle)


def _report(result: ScenarioResult) -> str:
    lines = [f"scenario {result.scenario.id}:"]
    lines += [
        f"  FAIL {f.id} (turn {f.turn}): {f.detail}" for f in result.verdict.failures
    ]
    for t in result.turns:
        did = ", ".join(
            ":".join(p for p in (a.kind, a.type, a.entity) if p) for a in t.actions
        )
        lines.append(
            f"  turn {t.n} [{', '.join(sorted(t.revealed))}] -> {did or 'nothing'}"
        )
    return "\n".join(lines)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.id)
async def test_scenario(world: EvalWorld, scenario: Scenario) -> None:
    result = await run_scenario(world, scenario)

    if scenario.must_fail:
        assert result.verdict.ids == set(scenario.must_fail), _report(result)
    else:
        assert result.verdict.ok, _report(result)


async def test_a_staff_action_that_does_not_happen_stops_the_run(
    world: EvalWorld,
) -> None:
    # Staff cannot take a chat that does not exist yet: grading on would be fiction.
    first = Scenario.model_validate(
        {
            "id": "staff-before-the-chat",
            "family_id": "unit",
            "journey": "smalltalk",
            "goal": "g",
            "opening_message": "Shop ơi",
            "max_turns": 1,
            "customer": [{"text": "Shop ơi", "staff": "take"}],
            "gold": {
                "basis": ["matrix:20"],
                "expectations": [
                    {"id": "silent", "when": {}, "then": {"kind": "silent"}}
                ],
            },
        }
    )

    with pytest.raises(StaffActionFailed, match="take returned unknown"):
        await run_scenario(world, first)


def test_scenarios_never_run_on_production_settings(world: EvalWorld) -> None:
    prod = replace(
        world, settings=world.settings.model_copy(update={"app_mode": "prod"})
    )

    with pytest.raises(ValueError, match="never run on production"):
        prod.run_settings()


def test_every_kind_of_rendered_value_is_reached_or_named_a_gap() -> None:
    assert set(REACHES) | set(VALUE_GAPS) == set(VALUE_KINDS.values())
    assert not set(REACHES) & set(VALUE_GAPS)


@pytest.mark.parametrize(("kind", "scenario_id"), sorted(REACHES.items()))
async def test_the_oracle_checks_this_kind_of_value_in_a_run(
    world: EvalWorld, kind: str, scenario_id: str
) -> None:
    result = await run_scenario(world, BY_ID[scenario_id])

    assert dict(result.checked).get(kind, 0) >= 1, result.checked
    assert result.verdict.ok, _report(result)
