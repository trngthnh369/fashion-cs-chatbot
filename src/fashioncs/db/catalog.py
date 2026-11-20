"""Catalog reads: styles, variants, stock, prices, promotions, sizes and shipping."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import (
    Category,
    Location,
    Price,
    SizeChart,
    SizeFitRule,
    Stock,
    Style,
    Variant,
)
from fashioncs.db.models import Promotion as PromotionRow
from fashioncs.db.models import ShippingRule as ShippingRuleRow
from fashioncs.domain.promotions import (
    Item,
    Promotion,
    RuleType,
    ScopeKind,
    Stacking,
    lowest_price,
)
from fashioncs.domain.shipping import Method, ShippingRule


async def get_style(session: AsyncSession, style_code: str) -> Style | None:
    return await session.get(Style, style_code)


async def get_category(session: AsyncSession, category_code: str) -> Category | None:
    return await session.get(Category, category_code)


async def get_variant(session: AsyncSession, sku: str) -> Variant | None:
    return await session.get(Variant, sku)


async def variants_of(session: AsyncSession, style_code: str) -> list[Variant]:
    rows = await session.scalars(
        select(Variant).where(Variant.style_code == style_code).order_by(Variant.sku)
    )
    return list(rows)


async def all_style_codes(session: AsyncSession) -> list[str]:
    return list(await session.scalars(select(Style.style_code)))


async def all_skus(session: AsyncSession) -> list[str]:
    return list(await session.scalars(select(Variant.sku)))


async def active_styles_in(
    session: AsyncSession, category_codes: Sequence[str]
) -> list[Style]:
    rows = await session.scalars(
        select(Style)
        .where(Style.category_code.in_(category_codes), Style.active.is_(True))
        .order_by(Style.style_code)
    )
    return list(rows)


async def variants_of_styles(
    session: AsyncSession, style_codes: Sequence[str]
) -> list[Variant]:
    rows = await session.scalars(
        select(Variant).where(Variant.style_code.in_(style_codes)).order_by(Variant.sku)
    )
    return list(rows)


async def in_stock_skus(session: AsyncSession, style_codes: Sequence[str]) -> set[str]:
    """SKUs of these styles with stock at any location (one query, no SKU list)."""
    rows = await session.scalars(
        select(Stock.sku)
        .join(Variant, Variant.sku == Stock.sku)
        .where(Variant.style_code.in_(style_codes), Stock.qty > 0)
        .distinct()
    )
    return set(rows)


async def all_categories(session: AsyncSession) -> dict[str, Category]:
    rows = await session.scalars(select(Category))
    return {c.category_code: c for c in rows}


async def stock_rows(
    session: AsyncSession, skus: Sequence[str], location: str | None = None
) -> list[Stock]:
    query = select(Stock).where(Stock.sku.in_(skus))
    if location is not None:
        query = query.where(Stock.location_code == location)
    return list(await session.scalars(query.order_by(Stock.sku, Stock.location_code)))


async def locations(session: AsyncSession, kind: str | None = None) -> list[Location]:
    query = select(Location).order_by(Location.location_code)
    if kind is not None:
        query = query.where(Location.kind == kind)
    return list(await session.scalars(query))


async def price_windows(session: AsyncSession, sku: str) -> list[Price]:
    rows = await session.scalars(
        select(Price).where(Price.sku == sku).order_by(Price.valid_from)
    )
    return list(rows)


def window_at(windows: Sequence[Price], at: datetime) -> Price | None:
    """The list-price window covering ``at`` (half-open), if exactly one does."""
    matches = [
        w
        for w in windows
        if w.valid_from <= at and (w.valid_to is None or at < w.valid_to)
    ]
    return matches[0] if len(matches) == 1 else None


def to_promotion(row: PromotionRow) -> Promotion:
    return Promotion(
        promo_id=row.promo_id,
        label=row.label,
        rule_type=RuleType(row.rule_type),
        value=row.value,
        scope_kind=ScopeKind(row.scope_kind),
        scope_values=frozenset(row.scope_values),
        valid_from=row.valid_from,
        valid_to=row.valid_to,
        stacking=Stacking(row.stacking),
        priority=row.priority,
        min_qty=row.min_qty,
        customer_tier=row.customer_tier,
    )


async def promotions(session: AsyncSession) -> list[Promotion]:
    rows = await session.scalars(select(PromotionRow).order_by(PromotionRow.promo_id))
    return [to_promotion(r) for r in rows]


def item_of(variant: Variant, style: Style) -> Item:
    return Item(
        sku=variant.sku,
        style_code=style.style_code,
        category_code=style.category_code,
    )


async def shipping_rules(session: AsyncSession) -> list[ShippingRule]:
    rows = await session.scalars(select(ShippingRuleRow))
    return [
        ShippingRule(
            rule_id=r.rule_id,
            city=r.city,
            method=Method(r.method),
            fee_vnd=r.fee_vnd,
            lead_min_days=r.lead_min_days,
            lead_max_days=r.lead_max_days,
        )
        for r in rows
    ]


async def fit_bands(
    session: AsyncSession, gender: str, size_line: str
) -> list[SizeFitRule]:
    rows = await session.scalars(
        select(SizeFitRule).where(
            SizeFitRule.gender == gender, SizeFitRule.size_line == size_line
        )
    )
    return list(rows)


async def size_charts(
    session: AsyncSession, gender: str, size_line: str
) -> dict[str, SizeChart]:
    rows = await session.scalars(
        select(SizeChart).where(
            SizeChart.gender == gender, SizeChart.size_line == size_line
        )
    )
    return {r.size: r for r in rows}


async def paid_floors(
    session: AsyncSession, at: datetime, tier: str | None = None
) -> dict[str, int]:
    """Per active style, the lowest price a customer pays at ``at``.

    One query for the SKUs with their list price in force, then the shared
    promotion rules (``domain.promotions``), so search filters on the same price
    ``get_price`` quotes.
    """
    rows = await session.execute(
        select(Variant, Style, Price)
        .join(Style, Style.style_code == Variant.style_code)
        .join(Price, Price.sku == Variant.sku)
        .where(
            Style.active.is_(True),
            Price.valid_from <= at,
            (Price.valid_to.is_(None)) | (Price.valid_to > at),
        )
    )
    by_style: dict[str, list[tuple[Item, int]]] = {}
    for variant, style, price in rows:
        by_style.setdefault(style.style_code, []).append(
            (item_of(variant, style), price.list_price)
        )
    promos = await promotions(session)
    floors: dict[str, int] = {}
    for code, priced in by_style.items():
        floor = lowest_price(priced, promos, at=at, tier=tier)
        if floor is not None:
            floors[code] = floor
    return floors
