"""Tier 2, local, real model, owner-triggered (Phase 7.5): ``fashioncs eval local``.

Every variant of the coverage set (``eval.families``) runs ``runs`` times
(3 by default): the simulated customer plays it (the fast tier), the bot
answers with its real model through the real turn runner (in process, so
quality only; latency is the HTTP-path runner's, ``eval.latency``). Built and
tested on fakes; the implementer never runs it.

Its own database, ``fashioncs_eval_test`` on this machine (created, migrated
and seeded when missing): bot data is cleared before every conversation,
because per-order lookup limits and the global budget window are shared on
one database, so a run must never inherit an earlier run's rows. Clearing
refuses any database whose name is not a ``*_test`` one.

Retrieval is the keyword fakes, as in Tier 1: Tier 2 measures the model and
the controller against a simulated customer, not retrieval quality (that is
``fashioncs eval e2e`` and the golden set).

Cost is estimated before it starts (``estimate``: the plan's per-turn bot
figure and the owner checklist's simulator token counts, at ``prices.toml``
rates, every conversation at its maximum turns) and measured after: the bot's
spend per conversation, and the simulator's apart.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.db.models import CONTROL_TABLES, OPERATIONAL_TABLES
from fashioncs.demo import LOOPBACK_HOSTS
from fashioncs.eval.families import SimScenario
from fashioncs.eval.scenario_run import EvalWorld
from fashioncs.eval.simulator import SimResult, run_simulated
from fashioncs.llm.port import LLMClient, Usage
from fashioncs.llm.pricing import PriceTable, cost_usd

EVAL_DB = "fashioncs_eval_test"
CLEARABLE = re.compile(r"fashioncs(?:_[a-z0-9]+){0,4}_test")
RUNS = 3
# plan.md cost section: about USD 0.001 per bot turn (USD 0.0075 for 8 turns).
BOT_TURN_USD = Decimal("0.001")
# Owner checklist: a simulated customer turn reads about 2,000 tokens, writes 200.
SIM_TURN_INPUT_TOKENS = 2000
SIM_TURN_OUTPUT_TOKENS = 200
# The run stops once its measured spend passes this multiple of the estimate.
CAP_FACTOR = 2


class ClearRefused(ValueError):
    """Bot data is cleared only in a ``*_test`` database on this machine."""


class SpendCapReached(RuntimeError):
    """The measured spend passed the cap; ``results`` holds what ran."""

    def __init__(self, results: list[SimResult], spent: Decimal, cap: Decimal):
        super().__init__(f"spend USD {spent:.4f} passed the cap USD {cap:.2f}")
        self.results = results


async def clear_bot_data(engine: AsyncEngine) -> None:
    """Empty the bot's operational and control tables (the seeded world stays).

    The name and host are read from the engine itself, never from the caller:
    only a ``*_test`` database on a loopback host is ever truncated."""
    database, host = engine.url.database or "", engine.url.host or ""
    if CLEARABLE.fullmatch(database) is None:
        raise ClearRefused(f"clearing refused on {database!r}: not a *_test database")
    if host not in LOOPBACK_HOSTS:
        raise ClearRefused(f"clearing refused on host {host!r}: not loopback")
    tables = ", ".join(f'"{name}"' for name in (*OPERATIONAL_TABLES, *CONTROL_TABLES))
    async with engine.begin() as conn:
        # Constant table names from the model module, never user input.
        await conn.execute(text(f"TRUNCATE {tables}"))


@dataclass(frozen=True, slots=True)
class Estimate:
    conversations: int
    turns: int  # at most
    bot_usd: Decimal
    simulator_usd: Decimal

    @property
    def total_usd(self) -> Decimal:
        return self.bot_usd + self.simulator_usd

    def line(self) -> str:
        return (
            f"{self.conversations} conversations, at most {self.turns} turns: about "
            f"USD {self.bot_usd:.2f} for the bot and USD {self.simulator_usd:.2f} "
            f"for the simulated customer (USD {self.total_usd:.2f} in all)"
        )


def estimate(
    scenarios: Sequence[SimScenario], runs: int, prices: PriceTable, sim_model: str
) -> Estimate:
    """An upper estimate: every conversation runs to its ``max_turns``."""
    turns = runs * sum(s.max_turns for s in scenarios)
    per_sim_turn = cost_usd(
        Usage(
            input_tokens=SIM_TURN_INPUT_TOKENS,
            output_tokens=SIM_TURN_OUTPUT_TOKENS,
            cache_read_tokens=0,
            cache_write_tokens=0,
            model=sim_model,
            latency_ms=0,
        ),
        prices,
    )
    return Estimate(
        conversations=runs * len(scenarios),
        turns=turns,
        bot_usd=BOT_TURN_USD * turns,
        simulator_usd=per_sim_turn * turns,
    )


async def run_tier2(
    world: EvalWorld,
    engine: AsyncEngine,
    scenarios: Sequence[SimScenario],
    customer: LLMClient,
    bot: LLMClient,
    prices: PriceTable,
    runs: int = RUNS,
    progress: Callable[[SimResult], None] | None = None,
    cap_usd: Decimal | None = None,
    after: Callable[[SimResult], Awaitable[Decimal]] | None = None,
) -> list[SimResult]:
    """Every variant ``runs`` times, one conversation at a time, each on a
    cleared database (shared limits never carry over). Past ``cap_usd`` of
    measured spend (the bot's and the simulator's) it stops with
    ``SpendCapReached``: the estimate is a plan, the cap is the limit.
    ``after`` runs on each result (the judge, ``eval.judge_tier2``) and
    returns what it spent, which the cap counts too."""
    if runs < 1:
        raise ValueError("runs is at least 1")
    results: list[SimResult] = []
    spent = Decimal(0)
    for scenario in scenarios:
        for run in range(1, runs + 1):
            await clear_bot_data(engine)
            result = await run_simulated(world, scenario, customer, bot, run, prices)
            results.append(result)
            spent += result.bot_cost_usd + result.sim_cost_usd
            if after is not None:
                spent += await after(result)
            if progress is not None:
                progress(result)
            if cap_usd is not None and spent > cap_usd:
                raise SpendCapReached(results, spent, cap_usd)
    return results
