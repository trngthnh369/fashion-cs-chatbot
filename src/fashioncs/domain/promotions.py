"""Deterministic promotion engine: the single source of a variant's final price.

Rules (shared by data validation, order generation and, from Phase 2, ``get_price``):

- A promotion is active when ``valid_from <= at < valid_to`` (half-open; open-ended
  when ``valid_to`` is None) and its scope covers the item.
- At most one **exclusive** promotion applies: the one with the largest discount on
  the list price; equal discounts are broken by higher ``priority``; a remaining tie
  is reported as ambiguous (data validation rejects it) and resolved by promo id so
  the result is still deterministic.
- **Stackable** promotions (loyalty tier discounts) then apply in priority order on
  the running price. A tier promotion applies only to a customer of that tier.
- A bundle promotion applies only when ``qty >= min_qty``.
- Percent discounts are rounded to the nearest 1,000 VND (half up); the final price
  is never negative and never above the list price.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum

VND_ROUNDING = Decimal(1000)
MAX_PERCENT = 100
MIN_BUNDLE_QTY = 2


class RuleType(StrEnum):
    """How a promotion computes its discount."""

    PERCENT = "percent"
    FIXED = "fixed"
    BUNDLE = "bundle"  # percent off each unit when qty >= min_qty
    TIER = "tier"  # percent off for one loyalty tier, always stackable


class Stacking(StrEnum):
    """Whether a promotion competes (exclusive) or adds on top (stackable)."""

    EXCLUSIVE = "exclusive"
    STACKABLE = "stackable"


class ScopeKind(StrEnum):
    """What a promotion's scope values refer to."""

    ALL = "all"
    CATEGORY = "category"
    STYLE = "style"
    SKU = "sku"


@dataclass(frozen=True, slots=True)
class Item:
    """The identity of what is being priced."""

    sku: str
    style_code: str
    category_code: str


@dataclass(frozen=True, slots=True)
class Promotion:
    """One promotion rule. ``value`` is percent points, or VND for ``FIXED``."""

    promo_id: str
    label: str
    rule_type: RuleType
    value: int
    scope_kind: ScopeKind
    scope_values: frozenset[str]
    valid_from: datetime
    valid_to: datetime | None
    stacking: Stacking
    priority: int = 0
    min_qty: int = 1
    customer_tier: str | None = None

    def __post_init__(self) -> None:
        # Rows come from JSON and the database as untyped values; reject a wrong
        # type here rather than letting it surface later as bad arithmetic.
        for name in ("value", "priority", "min_qty"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{self.promo_id}: {name} must be an int")
        if self.valid_from.tzinfo is None or (
            self.valid_to is not None and self.valid_to.tzinfo is None
        ):
            raise ValueError(f"{self.promo_id}: validity bounds must be timezone-aware")
        if self.valid_to is not None and self.valid_to <= self.valid_from:
            raise ValueError(f"{self.promo_id}: valid_to must be after valid_from")
        if self.rule_type is RuleType.FIXED:
            if self.value <= 0:
                raise ValueError(f"{self.promo_id}: fixed discount must be positive")
        elif not 0 < self.value <= MAX_PERCENT:
            raise ValueError(f"{self.promo_id}: percent must be in (0, 100]")
        if self.rule_type is RuleType.TIER and (
            self.customer_tier is None or self.stacking is not Stacking.STACKABLE
        ):
            raise ValueError(f"{self.promo_id}: tier promotions need a tier and stack")
        if self.rule_type is RuleType.BUNDLE and self.min_qty < MIN_BUNDLE_QTY:
            raise ValueError(f"{self.promo_id}: bundle promotions need min_qty >= 2")
        if self.min_qty < 1:
            raise ValueError(f"{self.promo_id}: min_qty must be >= 1")
        if self.scope_kind is not ScopeKind.ALL and not self.scope_values:
            raise ValueError(f"{self.promo_id}: scoped promotion without scope values")

    def is_active(self, at: datetime) -> bool:
        """Half-open validity check."""
        return self.valid_from <= at and (self.valid_to is None or at < self.valid_to)

    def covers(self, item: Item) -> bool:
        """Whether the scope includes ``item``."""
        match self.scope_kind:
            case ScopeKind.ALL:
                return True
            case ScopeKind.CATEGORY:
                return item.category_code in self.scope_values
            case ScopeKind.STYLE:
                return item.style_code in self.scope_values
            case ScopeKind.SKU:
                return item.sku in self.scope_values

    def applies(self, item: Item, *, at: datetime, tier: str | None, qty: int) -> bool:
        """Active, in scope, right tier and enough quantity."""
        if self.customer_tier is not None and self.customer_tier != tier:
            return False
        return self.is_active(at) and self.covers(item) and qty >= self.min_qty

    def discount_on(self, price: int) -> int:
        """Discount in VND on ``price`` (never more than ``price``)."""
        if self.rule_type is RuleType.FIXED:
            return min(self.value, price)
        raw = Decimal(price) * Decimal(self.value) / Decimal(MAX_PERCENT)
        rounded = (raw / VND_ROUNDING).quantize(
            Decimal(1), ROUND_HALF_UP
        ) * VND_ROUNDING
        return min(int(rounded), price)


@dataclass(frozen=True, slots=True)
class AppliedPromotion:
    """A promotion that changed the price, with its discount in VND."""

    promo_id: str
    label: str
    discount: int


@dataclass(frozen=True, slots=True)
class PriceResolution:
    """Final unit price and how it was reached."""

    list_price: int
    final_price: int
    applied: tuple[AppliedPromotion, ...]
    ambiguous: tuple[str, ...] = ()

    @property
    def total_discount(self) -> int:
        """List price minus final price."""
        return self.list_price - self.final_price


def resolve_price(
    list_price: int,
    promotions: Iterable[Promotion],
    *,
    at: datetime,
    item: Item,
    tier: str | None = None,
    qty: int = 1,
) -> PriceResolution:
    """Apply the promotion rules above to one unit of ``item``."""
    if list_price < 0:
        raise ValueError("list_price must not be negative")
    if at.tzinfo is None:
        raise ValueError("at must be timezone-aware")
    candidates = [p for p in promotions if p.applies(item, at=at, tier=tier, qty=qty)]
    exclusive = [p for p in candidates if p.stacking is Stacking.EXCLUSIVE]
    stackable = sorted(
        (p for p in candidates if p.stacking is Stacking.STACKABLE),
        key=lambda p: (-p.priority, p.promo_id),
    )

    applied: list[AppliedPromotion] = []
    ambiguous: tuple[str, ...] = ()
    price = list_price
    if exclusive:
        ranked = sorted(
            exclusive,
            key=lambda p: (-p.discount_on(list_price), -p.priority, p.promo_id),
        )
        best = ranked[0]
        best_key = (best.discount_on(list_price), best.priority)
        tied = [
            p.promo_id
            for p in ranked
            if (p.discount_on(list_price), p.priority) == best_key
        ]
        if len(tied) > 1:
            ambiguous = tuple(tied)
        discount = best.discount_on(price)
        if discount > 0:
            applied.append(AppliedPromotion(best.promo_id, best.label, discount))
            price -= discount
    for promo in stackable:
        discount = promo.discount_on(price)
        if discount > 0:
            applied.append(AppliedPromotion(promo.promo_id, promo.label, discount))
            price -= discount
    return PriceResolution(
        list_price=list_price,
        final_price=price,
        applied=tuple(applied),
        ambiguous=ambiguous,
    )


def lowest_price(
    priced: Iterable[tuple[Item, int]],
    promotions: Iterable[Promotion],
    *,
    at: datetime,
    tier: str | None = None,
) -> int | None:
    """The lowest unit price a customer pays for any of ``priced`` at ``at``.

    ``priced`` holds ``(item, list price at at)`` pairs, e.g. a style's SKUs; the
    product price filter compares this price, the one the customer pays.
    """
    promos = tuple(promotions)
    prices = [
        resolve_price(price, promos, at=at, item=item, tier=tier).final_price
        for item, price in priced
    ]
    return min(prices, default=None)
