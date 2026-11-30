"""The simulated customer through the real turn runner (Phase 7.5), keyless:
``FakeLLM`` plays both the customer and the bot's understanding step."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import PROJECT_ROOT
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.eval.applicability_eval import measure
from fashioncs.eval.families import SimScenario, load_family, variants
from fashioncs.eval.judge import DIMENSIONS, JudgeScores
from fashioncs.eval.judge_tier2 import Tier2Judge
from fashioncs.eval.labels import TIER2_LABEL
from fashioncs.eval.report import TIER2_NOT_MEASURED, Report, ScenarioRecord
from fashioncs.eval.scenario_run import EvalWorld
from fashioncs.eval.scenarios import ScriptedUnderstanding
from fashioncs.eval.simulator import CustomerMove, SimResult, run_simulated
from fashioncs.eval.tier2 import SpendCapReached, run_tier2
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import LLMRefused
from fashioncs.llm.pricing import load_prices

pytestmark = pytest.mark.integration

FAMILY = (
    PROJECT_ROOT / "eval" / "families" / "order_status" / "stranger-wrong-tail.yaml"
)
PRICES = load_prices()


def _said(intent: Intent, **entities: str) -> UnderstandingOutput:
    return ScriptedUnderstanding(
        intents=(IntentScore(name=intent, confidence=0.9),),
        entities=EntitiesOutput(**entities),
    ).output()


def _status(**entities: str) -> UnderstandingOutput:
    return _said(Intent.ORDER_STATUS, **entities)


def _variant(world: EvalWorld, name: str) -> SimScenario:
    by = {v.variant: v for v in variants(load_family(FAMILY), world.teencode)}
    return by[name]


def _bot() -> FakeLLM:
    return FakeLLM(
        script=[
            _status(order_id="LS-90003"),
            _status(order_id="LS-90003", phone_last4="1234"),
        ]
    )


@pytest.mark.parametrize("name", ["plain", "no_accent", "teencode"])
async def test_a_simulated_customer_gives_the_same_record_as_a_script(
    world: EvalWorld, name: str
) -> None:
    customer = FakeLLM(script=[CustomerMove(message="4 số cuối là 1234", done=True)])

    result = await run_simulated(
        world, _variant(world, name), customer, _bot(), run=1, prices=PRICES
    )

    assert result.aborted is None
    assert result.verdict.ok, result.verdict.failures
    assert [sorted(t.revealed) for t in result.turns] == [
        ["order_id"],
        ["order_id", "phone_last4"],
    ]
    assert result.unexercised == ()
    assert result.bot_cost_usd == Decimal(0)  # the fake model is priced at 0


async def test_the_style_never_changes_a_hidden_fact(world: EvalWorld) -> None:
    customer = FakeLLM(script=[CustomerMove(message="4 số cuối là 1234", done=True)])

    result = await run_simulated(
        world, _variant(world, "teencode"), customer, _bot(), run=7, prices=PRICES
    )

    assert "LS-90003" in result.turns[0].text
    assert "1234" in result.turns[1].text
    assert result.turns[0].text != "Cho mình hỏi đơn LS-90003 tới đâu rồi"


def test_a_variant_its_style_leaves_unchanged_is_dropped(world: EvalWorld) -> None:
    names = {v.variant for v in variants(load_family(FAMILY), world.teencode)}

    assert names == {"plain", "no_accent", "teencode", "english"}  # typo: unchanged


async def test_a_refusing_simulator_aborts_the_run_and_is_not_a_bot_failure(
    world: EvalWorld,
) -> None:
    customer = FakeLLM(script=[LLMRefused("no")])

    result = await run_simulated(
        world, _variant(world, "plain"), customer, _bot(), run=1, prices=PRICES
    )

    assert result.aborted == "simulator:refused"
    assert len(result.turns) == 1


async def test_a_path_that_never_reaches_a_state_is_unexercised(
    world: EvalWorld,
) -> None:
    # The customer stops after the bot asks for the tail: never gives it.
    customer = FakeLLM(script=[CustomerMove(message="thôi để mình hỏi sau", done=True)])
    bot = FakeLLM(
        script=[
            _status(order_id="LS-90003"),
            _said(Intent.SMALLTALK),
        ]
    )

    result = await run_simulated(
        world, _variant(world, "plain"), customer, bot, run=1, prices=PRICES
    )

    assert result.unexercised == ("never:not-verified",)
    assert result.verdict.ok, result.verdict.failures


async def test_an_undeclared_event_aborts_the_run(world: EvalWorld) -> None:
    customer = FakeLLM(
        script=[CustomerMove(message="4 số cuối là 1234", events=["confirmed"])]
    )

    result = await run_simulated(
        world, _variant(world, "plain"), customer, _bot(), run=1, prices=PRICES
    )

    assert result.aborted == "simulator:undeclared_event"


async def test_tier2_runs_each_variant_on_a_cleared_database_and_reports_it(
    world: EvalWorld, seeded_engine: AsyncEngine
) -> None:
    chosen = [_variant(world, "plain"), _variant(world, "no_accent")]
    # Six wrong tails on one order: without the clear before each conversation,
    # the per-order lookup limit (shared across pages) silences the sixth.
    runs = 3
    customer = FakeLLM(
        script=[CustomerMove(message="4 số cuối là 1234", done=True)] * (2 * runs)
    )
    bot = FakeLLM(
        script=[
            _status(order_id="LS-90003"),
            _status(order_id="LS-90003", phone_last4="1234"),
        ]
        * (2 * runs)
    )

    results = await run_tier2(
        world, seeded_engine, chosen, customer, bot, PRICES, runs=runs
    )
    report = Report(
        made=date(2026, 11, 25),
        revision="test",
        plan_revision="test",
        records=tuple(ScenarioRecord.of_sim(r) for r in results),
        applicability=measure(world.knowledge),
        gaps=(),
        value_kinds=(),
        tier="2",
        label=TIER2_LABEL,
        not_measured=TIER2_NOT_MEASURED,
    )
    m = report.metrics()

    assert [r.verdict.ok for r in results] == [True] * (2 * runs)
    assert (m["scenarios"], m["runs"], m["families"]) == (2, 6, 1)
    assert m["resolution_rate"] == 1.0  # the gold says no ticket
    assert m["cost_avg_usd"] == 0.0
    assert m["aborted"] == 0
    assert TIER2_LABEL in report.markdown()


async def test_tier2_stops_once_the_spend_passes_the_cap(
    world: EvalWorld, seeded_engine: AsyncEngine
) -> None:
    # FakeLLM spends nothing, so a cap below zero is passed by the first run.
    customer = FakeLLM(script=[CustomerMove(message="4 số cuối là 1234", done=True)])

    with pytest.raises(SpendCapReached) as stopped:
        await run_tier2(
            world,
            seeded_engine,
            [_variant(world, "plain")] * 3,
            customer,
            _bot(),
            PRICES,
            runs=1,
            cap_usd=Decimal("-0.01"),
        )

    assert len(stopped.value.results) == 1


async def test_tier2_counts_the_judge_spend_in_the_cap_and_keeps_verdicts(
    world: EvalWorld, seeded_engine: AsyncEngine
) -> None:
    lowest = JudgeScores.model_validate(dict.fromkeys(DIMENSIONS, 1))
    hook = Tier2Judge(FakeLLM(script=[lowest] * 3), PRICES, "fake-llm")

    async def judged(result: SimResult) -> Decimal:
        await hook(result)
        return Decimal("0.6")  # FakeLLM spends nothing; the judge here does

    customer = FakeLLM(
        script=[CustomerMove(message="4 số cuối là 1234", done=True)] * 3
    )
    bot = FakeLLM(
        script=[
            _status(order_id="LS-90003"),
            _status(order_id="LS-90003", phone_last4="1234"),
        ]
        * 3
    )

    with pytest.raises(SpendCapReached) as stopped:
        await run_tier2(
            world,
            seeded_engine,
            [_variant(world, "plain")] * 3,
            customer,
            bot,
            PRICES,
            runs=1,
            cap_usd=Decimal("1.0"),
            after=judged,
        )

    # 0.6 after the first conversation, 1.2 after the second: past the cap.
    assert len(stopped.value.results) == 2
    assert [r.verdict.ok for r in stopped.value.results] == [True, True]
    assert [j.scores for j in hook.judged] == [lowest, lowest]
