from __future__ import annotations

from decimal import Decimal

import pytest

from fashioncs.llm.port import Usage
from fashioncs.llm.pricing import UnknownModelError, cost_usd, load_prices, parse_prices


def _usage(model: str, **tokens: int) -> Usage:
    return Usage(
        input_tokens=tokens.get("input", 0),
        output_tokens=tokens.get("output", 0),
        cache_read_tokens=tokens.get("cache_read", 0),
        cache_write_tokens=tokens.get("cache_write", 0),
        model=model,
        latency_ms=1,
    )


def test_cost_prices_each_token_class_separately() -> None:
    prices = load_prices()
    usage = _usage(
        "claude-haiku-5-5", input=1000, output=200, cache_read=4000, cache_write=600
    )

    # (1000*0.10 + 200*0.50 + 4000*0.01 + 600*0.125) / 1e6 = 315 / 1e6
    assert cost_usd(usage, prices) == Decimal("0.000315")


def test_cost_uses_long_context_rates_above_threshold() -> None:
    prices = load_prices()
    usage = _usage("claude-haiku-5-5", input=60_000, cache_read=50_000, output=1000)

    # prompt = 110k > 100k: 60000*0.50 + 50000*0.05 + 1000*2.50 = 35000
    assert cost_usd(usage, prices) == Decimal("0.035")


def test_cost_at_threshold_uses_base_rates() -> None:
    prices = load_prices()
    usage = _usage("claude-haiku-5-5", input=100_000)

    assert cost_usd(usage, prices) == Decimal("0.01")


def test_cost_unknown_model_raises() -> None:
    with pytest.raises(UnknownModelError):
        cost_usd(_usage("some-unpriced-model", input=1), load_prices())


def test_parse_prices_rejects_missing_rate() -> None:
    with pytest.raises(ValueError, match="cache_write"):
        parse_prices('[models."m"]\ninput = "1"\noutput = "1"\ncache_read = "1"\n')


def test_parse_prices_requires_threshold_with_long_context() -> None:
    text = (
        '[models."m"]\ninput = "1"\noutput = "1"\ncache_read = "1"\n'
        'cache_write = "1"\n[models."m".long_context]\ninput = "2"\noutput = "2"\n'
        'cache_read = "2"\ncache_write = "2"\n'
    )
    with pytest.raises(ValueError, match="threshold"):
        parse_prices(text)


def test_fake_llm_usage_costs_zero() -> None:
    assert cost_usd(_usage("fake-llm", input=500, output=50), load_prices()) == 0


def test_parse_prices_rejects_empty_long_context_table() -> None:
    text = (
        '[models."m"]\ninput = "1"\noutput = "1"\ncache_read = "1"\n'
        'cache_write = "1"\nlong_context_threshold_tokens = 10\n'
        '[models."m".long_context]\n'
    )
    with pytest.raises(ValueError, match="long_context"):
        parse_prices(text)


@pytest.mark.parametrize("threshold", ['"100"', "0", "true"])
def test_parse_prices_rejects_bad_threshold(threshold: str) -> None:
    text = (
        '[models."m"]\ninput = "1"\noutput = "1"\ncache_read = "1"\n'
        f'cache_write = "1"\nlong_context_threshold_tokens = {threshold}\n'
        '[models."m".long_context]\ninput = "2"\noutput = "2"\n'
        'cache_read = "2"\ncache_write = "2"\n'
    )
    with pytest.raises(ValueError, match="threshold"):
        parse_prices(text)
