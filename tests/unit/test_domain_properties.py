"""Property-based tests for the pure rules behind the tools: price, shipping, size."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from fashioncs.data import spec
from fashioncs.domain.promotions import (
    Item,
    Promotion,
    RuleType,
    ScopeKind,
    Stacking,
    resolve_price,
)
from fashioncs.domain.shipping import ANY_CITY, Method, ShippingRule, quote
from fashioncs.domain.sizing import FitBand, NeedsMoreInfo, SizeAdvice, recommend

AT = datetime(2026, 11, 20, 12, tzinfo=UTC)
ITEM = Item(sku="SM001-BLK-M", style_code="SM001", category_code="SM")
TIERS = ("member", "silver", "gold")


@st.composite
def promotions(draw: st.DrawFn, index: int = 0) -> Promotion:
    rule = draw(st.sampled_from(list(RuleType)))
    tier = draw(st.sampled_from(TIERS)) if rule is RuleType.TIER else None
    stacking = (
        Stacking.STACKABLE
        if rule is RuleType.TIER
        else draw(st.sampled_from(list(Stacking)))
    )
    value = (
        draw(st.integers(1_000, 2_000_000))
        if rule is RuleType.FIXED
        else draw(st.integers(1, 100))
    )
    start = AT + timedelta(days=draw(st.integers(-30, 5)))
    length = draw(st.one_of(st.none(), st.integers(1, 60)))
    scope = draw(st.sampled_from([ScopeKind.ALL, ScopeKind.CATEGORY, ScopeKind.SKU]))
    values = {
        ScopeKind.ALL: frozenset(),
        ScopeKind.CATEGORY: frozenset({draw(st.sampled_from(["SM", "QT"]))}),
        ScopeKind.SKU: frozenset({draw(st.sampled_from([ITEM.sku, "QT001-BLK-30"]))}),
    }[scope]
    return Promotion(
        promo_id=f"P-{index}-{draw(st.integers(0, 9999))}",
        label="x",
        rule_type=rule,
        value=value,
        scope_kind=scope,
        scope_values=values,
        valid_from=start,
        valid_to=None if length is None else start + timedelta(days=length),
        stacking=stacking,
        priority=draw(st.integers(0, 5)),
        min_qty=draw(st.integers(2, 3)) if rule is RuleType.BUNDLE else 1,
        customer_tier=tier,
    )


promo_lists = st.lists(promotions(), max_size=6, unique_by=lambda p: p.promo_id)


@settings(max_examples=300, deadline=None)
@given(
    list_price=st.integers(0, 5_000_000),
    promos=promo_lists,
    tier=st.one_of(st.none(), st.sampled_from(TIERS)),
    qty=st.integers(1, 4),
)
def test_final_price_stays_between_zero_and_list_price(
    list_price: int, promos: list[Promotion], tier: str | None, qty: int
) -> None:
    result = resolve_price(list_price, promos, at=AT, item=ITEM, tier=tier, qty=qty)

    assert 0 <= result.final_price <= list_price
    assert sum(a.discount for a in result.applied) == list_price - result.final_price


@settings(max_examples=300, deadline=None)
@given(
    list_price=st.integers(1, 5_000_000),
    promos=promo_lists,
    tier=st.one_of(st.none(), st.sampled_from(TIERS)),
    qty=st.integers(1, 4),
)
def test_stacking_rules_hold(
    list_price: int, promos: list[Promotion], tier: str | None, qty: int
) -> None:
    by_id = {p.promo_id: p for p in promos}

    result = resolve_price(list_price, promos, at=AT, item=ITEM, tier=tier, qty=qty)

    applied = [by_id[a.promo_id] for a in result.applied]
    assert sum(p.stacking is Stacking.EXCLUSIVE for p in applied) <= 1
    for promo in applied:
        assert promo.is_active(AT)
        assert promo.covers(ITEM)
        assert promo.customer_tier in (None, tier)
        assert qty >= promo.min_qty


RULES = (
    ShippingRule("R-HN-STD", "Hà Nội", Method.STANDARD, 25_000, 1, 2),
    ShippingRule("R-HN-EXP", "Hà Nội", Method.EXPRESS, 45_000, 0, 1),
    ShippingRule("R-HN-PICK", "Hà Nội", Method.STORE_PICKUP, 0, 1, 2),
    ShippingRule("R-ANY-STD", ANY_CITY, Method.STANDARD, 35_000, 3, 5),
)


@settings(max_examples=300, deadline=None)
@given(
    city=st.sampled_from(["Hà Nội", "Cần Thơ"]),
    method=st.sampled_from(list(Method)),
    subtotal=st.integers(0, 3_000_000),
    threshold=st.integers(0, 2_000_000),
)
def test_shipping_fee_follows_the_rule_and_the_snapshot_threshold(
    city: str, method: Method, subtotal: int, threshold: int
) -> None:
    result = quote(
        RULES,
        city=city,
        method=method,
        subtotal_vnd=subtotal,
        free_threshold_vnd=threshold,
    )

    if city == "Cần Thơ" and method is not Method.STANDARD:
        assert result is None
        return
    assert result is not None
    assert result.rule.city in (city, ANY_CITY)
    if city == "Hà Nội":
        assert result.rule.city == city  # the city rule beats the nationwide rule
    free = method is Method.STANDARD and subtotal >= threshold
    assert result.free_shipping_applied is free
    assert result.fee_vnd == (0 if free else result.rule.fee_vnd)


BAND_SETS = [
    [FitBand(size, *band) for size, band in bands.items()]
    for bands in spec.FIT_BANDS.values()
]


@settings(max_examples=300, deadline=None)
@given(
    bands=st.sampled_from(BAND_SETS),
    height=st.one_of(st.none(), st.integers(140, 200)),
    weight=st.one_of(st.none(), st.integers(35, 110)),
    usual=st.one_of(st.none(), st.sampled_from(["S", "M", "L", "29", "XXL"])),
)
def test_size_is_never_guessed_from_fewer_than_two_signals(
    bands: list[FitBand], height: int | None, weight: int | None, usual: str | None
) -> None:
    result = recommend(bands, height_cm=height, weight_kg=weight, usual_size=usual)

    sizes = [b.size for b in bands]
    signals = (height is not None) + (weight is not None) + (usual in sizes)
    if signals < 2:
        assert isinstance(result, NeedsMoreInfo)
        assert result.fields
        return
    assert isinstance(result, SizeAdvice)
    assert result.size in sizes
    assert result.size not in result.alternatives
    assert set(result.alternatives) <= set(sizes)


@settings(max_examples=300, deadline=None)
@given(
    bands=st.sampled_from(BAND_SETS),
    height=st.integers(140, 200),
    weight=st.integers(35, 110),
)
def test_a_band_holding_both_body_signals_is_preferred(
    bands: list[FitBand], height: int, weight: int
) -> None:
    result = recommend(bands, height_cm=height, weight_kg=weight)

    assert isinstance(result, SizeAdvice)
    chosen = next(b for b in bands if b.size == result.size)
    if any(b.holds_height(height) and b.holds_weight(weight) for b in bands):
        assert chosen.holds_height(height)
        assert chosen.holds_weight(weight)
