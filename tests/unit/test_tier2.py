"""Tier 2 guards that need no database (Phase 7.5)."""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.eval.families import coverage_set
from fashioncs.eval.graders import Failure
from fashioncs.eval.simulator import exercised_nothing
from fashioncs.eval.tier2 import ClearRefused, clear_bot_data, estimate
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.pricing import load_prices

TEENCODE = load_teencode(PROJECT_ROOT / "knowledge" / "teencode.yaml")
SET = coverage_set(PROJECT_ROOT / "eval" / "families", TEENCODE)


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("postgresql+asyncpg://u@127.0.0.1/fashioncs", "not a \\*_test database"),
        ("postgresql+asyncpg://u@db.example.net/fashioncs_test", "not loopback"),
    ],
)
async def test_clearing_reads_the_engine_and_refuses_before_connecting(
    url: str, message: str
) -> None:
    engine = create_async_engine(url)  # nothing listens there: no connection made
    try:
        with pytest.raises(ClearRefused, match=message):
            await clear_bot_data(engine)
    finally:
        await engine.dispose()


def test_the_estimate_counts_every_turn_of_every_run() -> None:
    planned = estimate(SET, 3, load_prices(), Settings(_env_file=None).llm_fast_model)

    assert planned.conversations == 3 * len(SET)
    assert planned.turns == 3 * sum(s.max_turns for s in SET)
    assert planned.total_usd == planned.bot_usd + planned.simulator_usd > 0


def test_a_clean_run_that_exercised_nothing_is_not_a_pass() -> None:
    s = next(x for x in SET if len(x.gold.expectations) == 2)
    ids = [f"never:{e.id}" for e in s.gold.expectations]
    failure = Failure("forbid:x", 1, "")

    assert exercised_nothing(s, [], ids)
    assert not exercised_nothing(s, [], ids[:1])  # one expectation was graded
    assert not exercised_nothing(s, [failure], ids)  # a real failure is graded
