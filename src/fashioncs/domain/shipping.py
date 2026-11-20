"""Shipping fee rules: the single implementation behind ``get_shipping_quote``.

Rules (shared by the order simulator, data validation and the tools):

- A city-specific rule wins over the ``*`` (any other city) rule for the same method.
- A method with no rule for the city and no ``*`` rule is not offered there.
- Standard delivery is free when the order subtotal reaches the free-shipping
  threshold of the policy snapshot in force; express and pickup fees never change.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

ANY_CITY = "*"


class Method(StrEnum):
    STANDARD = "standard"
    EXPRESS = "express"
    STORE_PICKUP = "store_pickup"


@dataclass(frozen=True, slots=True)
class ShippingRule:
    rule_id: str
    city: str  # ANY_CITY = any other city
    method: Method
    fee_vnd: int
    lead_min_days: int
    lead_max_days: int

    def __post_init__(self) -> None:
        if self.fee_vnd < 0:
            raise ValueError(f"{self.rule_id}: fee must not be negative")
        if not 0 <= self.lead_min_days <= self.lead_max_days:
            raise ValueError(f"{self.rule_id}: lead time range is invalid")


@dataclass(frozen=True, slots=True)
class ShippingQuote:
    rule: ShippingRule
    fee_vnd: int
    free_shipping_applied: bool


def find_rule(
    rules: Iterable[ShippingRule], city: str, method: Method
) -> ShippingRule | None:
    """City-specific rule first, then the ``*`` fallback; None if not offered."""
    candidates = [r for r in rules if r.method is method]
    for wanted in (city, ANY_CITY):
        for rule in candidates:
            if rule.city == wanted:
                return rule
    return None


def quote(
    rules: Iterable[ShippingRule],
    *,
    city: str,
    method: Method,
    subtotal_vnd: int,
    free_threshold_vnd: int,
) -> ShippingQuote | None:
    """The fee for one order, or None when ``method`` is not offered in ``city``."""
    if subtotal_vnd < 0:
        raise ValueError("subtotal must not be negative")
    rule = find_rule(rules, city, method)
    if rule is None:
        return None
    if method is Method.STANDARD and subtotal_vnd >= free_threshold_vnd:
        return ShippingQuote(rule, 0, True)
    return ShippingQuote(rule, rule.fee_vnd, False)
