"""Cost of a call from its ``Usage`` and a price table kept in TOML, not code.

Cache reads and writes are priced separately from uncached input (idea credited
to GoClaw ``internal/tracing/cost.go``; ideas only, no code copied).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any

from fashioncs.llm.port import Usage

PER_MILLION = Decimal(1_000_000)


class UnknownModelError(LookupError):
    """The price table has no row for this model."""


@dataclass(frozen=True, slots=True)
class Rates:
    """USD per million tokens."""

    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """Standard rates plus optional long-context rates above a prompt-size threshold."""

    base: Rates
    long_context: Rates | None = None
    long_context_threshold_tokens: int | None = None

    def rates_for(self, prompt_tokens: int) -> Rates:
        """Pick the rate row that applies to a prompt of ``prompt_tokens``."""
        if (
            self.long_context is not None
            and self.long_context_threshold_tokens is not None
            and prompt_tokens > self.long_context_threshold_tokens
        ):
            return self.long_context
        return self.base


PriceTable = dict[str, ModelPrice]


def _rates(raw: dict[str, Any], where: str) -> Rates:
    try:
        return Rates(
            input=Decimal(str(raw["input"])),
            output=Decimal(str(raw["output"])),
            cache_read=Decimal(str(raw["cache_read"])),
            cache_write=Decimal(str(raw["cache_write"])),
        )
    except KeyError as exc:
        raise ValueError(f"price table {where} is missing {exc.args[0]!r}") from exc


def parse_prices(text: str) -> PriceTable:
    """Parse a TOML price table."""
    data = tomllib.loads(text)
    table: PriceTable = {}
    for model, raw in data.get("models", {}).items():
        long_raw = raw.get("long_context")
        threshold = raw.get("long_context_threshold_tokens")
        if (long_raw is None) != (threshold is None):
            raise ValueError(
                f"price table {model}: long_context and its threshold go together"
            )
        if threshold is not None and (
            not isinstance(threshold, int)
            or isinstance(threshold, bool)
            or threshold <= 0
        ):
            raise ValueError(f"price table {model}: threshold must be a positive int")
        table[model] = ModelPrice(
            base=_rates(raw, model),
            long_context=_rates(long_raw, f"{model}.long_context")
            if long_raw is not None
            else None,
            long_context_threshold_tokens=threshold,
        )
    if not table:
        raise ValueError("price table has no models")
    return table


def load_prices(path: Path | None = None) -> PriceTable:
    """Load the price table from ``path``, or the packaged ``prices.toml``."""
    if path is not None:
        return parse_prices(path.read_text(encoding="utf-8"))
    packaged = resources.files("fashioncs.llm").joinpath("prices.toml")
    return parse_prices(packaged.read_text(encoding="utf-8"))


def cost_usd(usage: Usage, prices: PriceTable) -> Decimal:
    """Exact USD cost of one call; raises ``UnknownModelError`` for unpriced models."""
    price = prices.get(usage.model)
    if price is None:
        raise UnknownModelError(usage.model)
    rates = price.rates_for(usage.prompt_tokens)
    total = (
        usage.input_tokens * rates.input
        + usage.output_tokens * rates.output
        + usage.cache_read_tokens * rates.cache_read
        + usage.cache_write_tokens * rates.cache_write
    )
    return total / PER_MILLION
