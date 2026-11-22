"""The cost cap as pure code: the worst-case bound, windows, reactions, the breaker."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from fashioncs.config import Settings
from fashioncs.db.budget import window_start
from fashioncs.db.operations import BUDGET_OF, UNCAPPED, AlertKind
from fashioncs.engine.llm_outcome import reaction
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
    understand,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.budget import (
    BudgetLimits,
    TurnVerdict,
    request_bytes,
    schema_bytes,
    worst_case,
)
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.fallback import Candidate, FallbackLLM
from fashioncs.llm.port import (
    LLMInvalidOutput,
    LLMOverloaded,
    LLMRequest,
    Message,
    Tier,
    Usage,
)
from fashioncs.llm.pricing import UnknownModelError, cost_usd, load_prices

PRICES = load_prices()
SETTINGS = Settings(_env_file=None)
LIMITS = BudgetLimits.from_settings(SETTINGS)
ROOT = Path(__file__).resolve().parents[2]
TEENCODE = load_teencode(ROOT / "knowledge" / "teencode.yaml")


def _request(text: str, max_tokens: int = 1024, tier: Tier = Tier.FAST) -> LLMRequest:
    return LLMRequest(
        system="Bạn là trợ lý của shop. " * 40,
        messages=(Message("user", text),),
        tier=tier,
        max_tokens=max_tokens,
    )


# --- the bound -------------------------------------------------------------------


@given(
    text=st.text(min_size=1, max_size=400),
    output=st.integers(min_value=0, max_value=1024),
    cached=st.floats(min_value=0, max_value=1),
    written=st.floats(min_value=0, max_value=1),
)
def test_the_worst_case_bounds_any_usage_the_request_can_produce(
    text: str, output: int, cached: float, written: float
) -> None:
    # Any split of at most bytes-sent prompt tokens into uncached, cache-read and
    # cache-write, and any output up to max_tokens, costs no more than the bound.
    request = _request(text)
    sent = request_bytes(request)
    prompt = sent + LIMITS.overhead_tokens
    read = int(prompt * cached)
    write = int((prompt - read) * written)
    usage = Usage(
        input_tokens=prompt - read - write,
        output_tokens=output,
        cache_read_tokens=read,
        cache_write_tokens=write,
        model=SETTINGS.llm_fast_model,
        latency_ms=0,
    )
    once = replace(LIMITS, attempts=1)
    assert cost_usd(usage, PRICES) <= worst_case(request, sent, PRICES, once)


def test_the_bound_counts_the_sdk_attempts_and_every_model_of_the_tier() -> None:
    request = _request("áo sơ mi")
    sent = request_bytes(request)
    one = worst_case(request, sent, PRICES, replace(LIMITS, attempts=1))
    two = worst_case(request, sent, PRICES, replace(LIMITS, attempts=2))
    both = replace(
        LIMITS,
        attempts=1,
        models={**LIMITS.models, Tier.FAST: ("claude-haiku-5-5", "claude-sonnet-5-5")},
    )
    assert two == one * 2
    # A fallback chain can bill each candidate: the bound is their sum.
    haiku_only = worst_case(request, sent, PRICES, once := replace(LIMITS, attempts=1))
    sonnet_only = worst_case(
        request,
        sent,
        PRICES,
        replace(once, models={**LIMITS.models, Tier.FAST: ("claude-sonnet-5-5",)}),
    )
    assert worst_case(request, sent, PRICES, both) == haiku_only + sonnet_only


def test_the_bound_uses_long_context_rates_above_the_threshold() -> None:
    request = _request("a", max_tokens=1)
    once = replace(LIMITS, attempts=1)
    sent = 200_000  # past the fast model's long-context threshold
    long = PRICES[SETTINGS.llm_fast_model].long_context
    assert long is not None
    prompt = sent + LIMITS.overhead_tokens
    expected = (prompt * max(long.input, long.cache_write) + long.output) / 1_000_000

    assert worst_case(request, sent, PRICES, once) == expected


def test_schema_bytes_are_part_of_what_is_sent() -> None:
    assert schema_bytes(UnderstandingOutput) > 500


def test_an_unpriced_model_fails_loudly() -> None:
    limits = replace(LIMITS, models={Tier.FAST: ("model-x",), Tier.STRONG: ()})
    with pytest.raises(UnknownModelError):
        limits.check_priced(PRICES)


def test_scopes_come_in_the_one_lock_order() -> None:
    keys = [s.key for s in LIMITS.scopes("cv-1", "page-1")]
    assert keys == ["conversation:cv-1", "page:page-1", "global"]
    caps = [s.turn_cap for s in LIMITS.scopes("cv-1", "page-1")]
    assert caps == [None, SETTINGS.budget_page_turns, SETTINGS.budget_global_turns]


def test_windows_are_fixed_and_the_same_everywhere() -> None:
    hour = timedelta(hours=1)
    a = window_start(datetime(2026, 11, 22, 10, 5, tzinfo=UTC), hour)
    b = window_start(datetime(2026, 11, 22, 10, 59, tzinfo=UTC), hour)
    c = window_start(datetime(2026, 11, 22, 11, 0, tzinfo=UTC), hour)
    assert a == b == datetime(2026, 11, 22, 10, 0, tzinfo=UTC)
    assert c == a + hour


@pytest.mark.parametrize(
    "env",
    [
        {"budget_page_usd": Decimal("30"), "budget_global_usd": Decimal("20")},
        {"budget_page_turns": 6000, "budget_global_turns": 5000},
        {"budget_conversation_usd": Decimal("0")},
        {"llm_understand_max_tokens": 10},
        {"budget_conversation_usd": Decimal("6"), "budget_page_usd": Decimal("5")},
        {"budget_page_window_minutes": 120, "budget_global_window_minutes": 60},
    ],
)
def test_budget_settings_refuse_an_inconsistent_value(env: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **env)


def test_the_token_bounds_keep_todays_values() -> None:
    # The replay hashes of recorded understanding calls depend on them.
    assert (SETTINGS.llm_understand_max_tokens, SETTINGS.llm_fallback_max_tokens) == (
        1024,
        512,
    )


def test_every_alert_kind_has_a_budget_or_is_uncapped() -> None:
    assert set(AlertKind) == set(BUDGET_OF) | set(UNCAPPED)
    assert not set(BUDGET_OF) & set(UNCAPPED)


# --- reactions -------------------------------------------------------------------


def _outcome(source: str = "model", commit: bool = False) -> Any:
    return SimpleNamespace(
        understanding=SimpleNamespace(source=source),
        commit=object() if commit else None,
    )


@pytest.mark.parametrize(
    ("verdict", "source", "commit", "expected"),
    [
        (TurnVerdict(), "model", False, "none"),
        (TurnVerdict(refused_scope="conversation:cv-1"), "model", False, "cost_cap"),
        (TurnVerdict(refused_scope="conversation:cv-1"), "fallback", False, "cost_cap"),
        (TurnVerdict(refused_scope="page:p"), "fallback", False, "shared_budget"),
        (TurnVerdict(refused_scope="global"), "fallback", False, "shared_budget"),
        (TurnVerdict(refused_scope="page:p"), "model", False, "none"),
        (TurnVerdict(model_refused=True), "fallback", False, "model_refused"),
        (TurnVerdict(outage=True), "fallback", False, "outage"),
        (TurnVerdict(outage=True), "model", False, "none"),
        (TurnVerdict(provider_rejected=True), "fallback", False, "outage"),
        (TurnVerdict(refused_scope="conversation:cv-1"), "model", True, "none"),
    ],
)
def test_the_reaction_follows_the_verdict(
    verdict: TurnVerdict, source: str, commit: bool, expected: str
) -> None:
    assert reaction(verdict, _outcome(source, commit)) == expected


# --- row 16 and the breaker ------------------------------------------------------


def _hello() -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=Intent.SMALLTALK, confidence=0.9)],
        entities=EntitiesOutput(),
        normalized_query=None,
        language="vi",
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
    )


async def test_an_invalid_output_is_tried_once_more() -> None:
    llm = FakeLLM(script=[LLMInvalidOutput("bad"), _hello()])

    u = await understand(llm, "chào shop", teencode=TEENCODE)

    assert u.source == "model"
    assert len(llm.calls) == 2


async def test_a_second_invalid_output_gives_the_clarifying_reading() -> None:
    llm = FakeLLM(script=[LLMInvalidOutput("bad"), LLMInvalidOutput("bad again")])

    u = await understand(llm, "chào shop", teencode=TEENCODE)

    assert (u.source, u.error) == ("fallback", "LLMInvalidOutput")
    assert len(llm.calls) == 2


async def test_a_provider_error_is_not_retried_by_understand() -> None:
    llm = FakeLLM(script=[LLMOverloaded("busy")])

    u = await understand(llm, "chào shop", teencode=TEENCODE)

    assert u.source == "fallback"
    assert len(llm.calls) == 1


async def test_the_breaker_opens_when_every_candidate_cools_down() -> None:
    now = [0.0]
    breaker = FallbackLLM(
        [Candidate("a", FakeLLM(script=[LLMOverloaded("busy")]))],
        failure_threshold=1,
        cooldown_s=60,
        clock=lambda: now[0],
    )
    assert not breaker.is_open()

    u = await understand(breaker, "chào shop", teencode=TEENCODE)

    assert u.source == "fallback"
    assert breaker.is_open()
    now[0] = 61.0
    assert not breaker.is_open()


async def test_the_breaker_takes_its_thresholds_from_config() -> None:
    settings = Settings(
        _env_file=None, llm_fallback_failure_threshold=2, llm_fallback_cooldown_s=5
    )
    now = [0.0]
    failing = FakeLLM(script=[LLMOverloaded("busy"), LLMOverloaded("busy")])
    breaker = FallbackLLM.from_settings(
        [Candidate("a", failing)], settings, clock=lambda: now[0]
    )

    await understand(breaker, "chào shop", teencode=TEENCODE)
    assert not breaker.is_open()  # one failure, threshold two
    await understand(breaker, "chào shop", teencode=TEENCODE)
    assert breaker.is_open()
    now[0] = 6.0
    assert not breaker.is_open()  # five-second cooldown
