from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from fashioncs.domain.promotions import (
    Item,
    Promotion,
    RuleType,
    ScopeKind,
    Stacking,
    resolve_price,
)

T0 = datetime(2026, 11, 1, tzinfo=UTC)
T1 = datetime(2026, 11, 10, tzinfo=UTC)
KNIT = Item(sku="KN001-BLK-M", style_code="KN001", category_code="KN")
POLO = Item(sku="PL001-WHT-M", style_code="PL001", category_code="PL")


def promo(
    promo_id: str,
    value: int,
    *,
    rule_type: RuleType = RuleType.PERCENT,
    scope: tuple[ScopeKind, frozenset[str]] = (ScopeKind.ALL, frozenset()),
    valid_from: datetime = T0,
    valid_to: datetime | None = T1,
    stacking: Stacking = Stacking.EXCLUSIVE,
    priority: int = 0,
    min_qty: int = 1,
    tier: str | None = None,
) -> Promotion:
    return Promotion(
        promo_id=promo_id,
        label=promo_id,
        rule_type=rule_type,
        value=value,
        scope_kind=scope[0],
        scope_values=scope[1],
        valid_from=valid_from,
        valid_to=valid_to,
        stacking=stacking,
        priority=priority,
        min_qty=min_qty,
        customer_tier=tier,
    )


def tier_promo(tier: str, value: int) -> Promotion:
    return promo(
        f"TIER-{tier}",
        value,
        rule_type=RuleType.TIER,
        valid_to=None,
        stacking=Stacking.STACKABLE,
        tier=tier,
    )


def test_validity_is_half_open() -> None:
    p = promo("P", 20)

    assert resolve_price(500_000, [p], at=T0, item=KNIT).final_price == 400_000
    before = T0 - timedelta(seconds=1)
    assert resolve_price(500_000, [p], at=before, item=KNIT).final_price == 500_000
    assert resolve_price(500_000, [p], at=T1, item=KNIT).final_price == 500_000
    last = T1 - timedelta(seconds=1)
    assert resolve_price(500_000, [p], at=last, item=KNIT).final_price == 400_000


def test_exclusive_promotions_pick_the_largest_discount() -> None:
    small = promo("SMALL", 10, priority=99)
    large = promo("LARGE", 20)

    result = resolve_price(500_000, [small, large], at=T0, item=KNIT)

    assert [a.promo_id for a in result.applied] == ["LARGE"]
    assert result.final_price == 400_000
    assert result.ambiguous == ()


def test_equal_discounts_are_broken_by_priority() -> None:
    low = promo("A-LOW", 20, priority=1)
    high = promo("B-HIGH", 20, priority=5)

    result = resolve_price(500_000, [low, high], at=T0, item=KNIT)

    assert [a.promo_id for a in result.applied] == ["B-HIGH"]
    assert result.ambiguous == ()


def test_full_tie_is_flagged_but_resolved_deterministically() -> None:
    first = promo("B", 20, priority=5)
    second = promo("A", 20, priority=5)

    result = resolve_price(500_000, [first, second], at=T0, item=KNIT)
    again = resolve_price(500_000, [second, first], at=T0, item=KNIT)

    assert result.ambiguous == ("A", "B")
    assert result == again
    assert [a.promo_id for a in result.applied] == ["A"]


def test_fixed_versus_percent_compares_actual_discounts() -> None:
    fixed = promo("FIXED", 150_000, rule_type=RuleType.FIXED)
    percent = promo("PCT", 20)

    cheap = resolve_price(500_000, [fixed, percent], at=T0, item=KNIT)
    pricey = resolve_price(1_000_000, [fixed, percent], at=T0, item=KNIT)

    assert [a.promo_id for a in cheap.applied] == ["FIXED"]
    assert [a.promo_id for a in pricey.applied] == ["PCT"]


def test_tier_discount_stacks_only_for_that_tier() -> None:
    sale = promo("SALE", 25)
    gold = tier_promo("gold", 10)

    member = resolve_price(539_000, [sale, gold], at=T0, item=KNIT)
    gold_member = resolve_price(539_000, [sale, gold], at=T0, item=KNIT, tier="gold")

    assert member.final_price == 404_000  # 25% = 134,750 -> 135,000
    assert gold_member.final_price == 364_000  # 10% of 404,000 = 40,400 -> 40,000
    assert [a.promo_id for a in gold_member.applied] == ["SALE", "TIER-gold"]


def test_bundle_needs_the_minimum_quantity() -> None:
    bundle = promo(
        "POLO2",
        10,
        rule_type=RuleType.BUNDLE,
        scope=(ScopeKind.CATEGORY, frozenset({"PL"})),
        min_qty=2,
    )

    one = resolve_price(399_000, [bundle], at=T0, item=POLO, qty=1)
    two = resolve_price(399_000, [bundle], at=T0, item=POLO, qty=2)

    assert one.final_price == 399_000
    assert two.final_price == 359_000


def test_scope_limits_which_items_are_discounted() -> None:
    knit_only = promo("KNIT", 20, scope=(ScopeKind.CATEGORY, frozenset({"KN"})))

    assert resolve_price(500_000, [knit_only], at=T0, item=POLO).applied == ()


def test_final_price_is_never_negative_or_above_list() -> None:
    huge = promo("HUGE", 2_000_000, rule_type=RuleType.FIXED)
    everything = [huge, tier_promo("gold", 100)]

    result = resolve_price(300_000, everything, at=T0, item=KNIT, tier="gold")

    assert result.final_price == 0
    assert 0 <= result.final_price <= result.list_price


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"value": 0}, "percent"),
        ({"value": 101}, "percent"),
        ({"valid_to": T0}, "after"),
        ({"rule_type": RuleType.BUNDLE, "min_qty": 1}, "min_qty"),
        ({"rule_type": RuleType.TIER, "stacking": Stacking.STACKABLE}, "tier"),
        ({"scope": (ScopeKind.STYLE, frozenset())}, "scope"),
    ],
)
def test_invalid_promotions_are_rejected(
    kwargs: dict[str, object], message: str
) -> None:
    base: dict[str, object] = {"value": 10}
    base.update(kwargs)
    value = base.pop("value")
    with pytest.raises(ValueError, match=message):
        promo("BAD", value, **base)  # type: ignore[arg-type]


def test_naive_datetimes_are_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        promo("NAIVE", 10, valid_from=datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="aware"):
        resolve_price(100_000, [], at=datetime(2026, 1, 1), item=KNIT)


def test_tier_restricted_exclusive_promotion_applies_only_to_that_tier() -> None:
    members_sale = promo("P-GOLD-ONLY", 20, tier="gold")
    at = T0 + timedelta(days=1)

    gold = resolve_price(500_000, (members_sale,), at=at, item=KNIT, tier="gold")
    silver = resolve_price(500_000, (members_sale,), at=at, item=KNIT, tier="silver")

    assert [a.promo_id for a in gold.applied] == ["P-GOLD-ONLY"]
    assert silver.applied == ()


@pytest.mark.parametrize("field", ["value", "priority", "min_qty"])
def test_untyped_numbers_from_rows_are_rejected(field: str) -> None:
    kwargs: dict[str, object] = {"value": 10, field: "10"}
    if field == "value":
        kwargs = {"value": "10"}
    value = kwargs.pop("value", 10)

    with pytest.raises(TypeError, match=field):
        promo("BAD", value, **kwargs)  # type: ignore[arg-type]
