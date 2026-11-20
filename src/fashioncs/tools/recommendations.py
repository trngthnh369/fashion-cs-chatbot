"""``get_recommendations``: up to three in-stock styles that pair with a style.

Pairing is by category (``domain.pairing``), gender and colour. When the customer's
size is given and the candidate uses the same size line, the candidate must have
that size in stock; a candidate on another size line (jeans after a shirt) needs
stock in any size and reports ``in_stock_in_size = false``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db import catalog as repo
from fashioncs.db.models import Style, Variant
from fashioncs.domain.pairing import (
    CATEGORY_PAIRS,
    ColorMatch,
    color_match,
    genders_match,
)
from fashioncs.domain.promotions import Promotion, Stacking
from fashioncs.tools.base import (
    ErrorCode,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ok,
    tool,
)
from fashioncs.tools.fields import Code, SizeCode

MAX_RECOMMENDATIONS = 3


class RecommendationsInput(Schema):
    style_code: Code
    size: SizeCode | None = None
    limit: int = Field(default=MAX_RECOMMENDATIONS, ge=1, le=MAX_RECOMMENDATIONS)


class Recommendation(Schema):
    style_code: str
    name: str
    reason: str
    pair_category: str
    color_match: ColorMatch
    in_stock_in_size: bool
    has_promo: bool


class RecommendationList(Schema):
    items: tuple[Recommendation, ...]


@dataclass(frozen=True, slots=True)
class _Catalog:
    """The candidate styles of the anchor's pairing categories, with stock."""

    anchor: Style
    anchor_line: str
    anchor_colors: frozenset[str]
    lines: dict[str, str]  # category code -> size line
    styles: list[Style]
    variants: dict[str, list[Variant]]  # style code -> variants
    in_stock: frozenset[str]
    promos: list[Promotion]


async def _load(session: AsyncSession, style_code: str) -> _Catalog:
    anchor = await repo.get_style(session, style_code)
    if anchor is None:
        raise ToolError(ErrorCode.NOT_FOUND, "no such product")
    categories = await repo.all_categories(session)
    pairs = CATEGORY_PAIRS.get(anchor.category_code, ())
    wanted = (anchor.category_code, *pairs)
    if any(code not in categories for code in wanted):
        raise ToolError(ErrorCode.UNAVAILABLE, "catalog is inconsistent")
    styles = await repo.active_styles_in(session, pairs)
    variants: dict[str, list[Variant]] = defaultdict(list)
    codes = [anchor.style_code, *(s.style_code for s in styles)]
    for variant in await repo.variants_of_styles(session, codes):
        variants[variant.style_code].append(variant)
    return _Catalog(
        anchor=anchor,
        anchor_line=categories[anchor.category_code].size_line,
        anchor_colors=frozenset(v.color_code for v in variants[anchor.style_code]),
        lines={code: categories[code].size_line for code in wanted},
        styles=styles,
        variants=variants,
        in_stock=frozenset(await repo.in_stock_skus(session, codes)),
        promos=await repo.promotions(session),
    )


def _candidate(
    catalog: _Catalog, style: Style, size: str | None, now: datetime
) -> tuple[tuple[int, int, str], Recommendation] | None:
    """A ranked recommendation, or None when the style does not pair or is out."""
    if not genders_match(catalog.anchor.gender, style.gender):
        return None
    same_line = catalog.lines[style.category_code] == catalog.anchor_line
    stocked = [
        v for v in catalog.variants[style.style_code] if v.sku in catalog.in_stock
    ]
    if size is not None and same_line:
        stocked = [v for v in stocked if v.size == size]
    matches = {
        m
        for v in stocked
        for a in catalog.anchor_colors
        if (m := color_match(a, v.color_code)) is not None
    }
    if not matches:
        return None
    match = ColorMatch.SAME if ColorMatch.SAME in matches else ColorMatch.NEUTRAL
    pairs = CATEGORY_PAIRS[catalog.anchor.category_code]
    rank = (
        pairs.index(style.category_code),
        int(match is not ColorMatch.SAME),
        style.style_code,
    )
    recommendation = Recommendation(
        style_code=style.style_code,
        name=style.name,
        reason="category_pairing",
        pair_category=style.category_code,
        color_match=match,
        in_stock_in_size=size is not None and same_line,
        has_promo=_has_promo(catalog.variants[style.style_code], style, catalog, now),
    )
    return rank, recommendation


def _has_promo(
    variants: list[Variant], style: Style, catalog: _Catalog, now: datetime
) -> bool:
    return any(
        p.stacking is Stacking.EXCLUSIVE
        and p.customer_tier is None
        and p.is_active(now)
        and p.covers(repo.item_of(v, style))
        for p in catalog.promos
        for v in variants
    )


@tool("get_recommendations", ToolKind.READ, RecommendationsInput, RecommendationList)
async def get_recommendations(
    inp: RecommendationsInput, ctx: ToolContext
) -> Ok[RecommendationList]:
    async with ctx.sessions() as session:
        catalog = await _load(session, inp.style_code)
    now = ctx.now()
    ranked = [
        candidate
        for style in catalog.styles
        if (candidate := _candidate(catalog, style, inp.size, now)) is not None
    ]
    ranked.sort(key=lambda entry: entry[0])
    chosen = _one_per_category(ranked, inp.limit)
    return ok(RecommendationList(items=tuple(chosen)), ctx, "catalog+stock")


def _one_per_category(
    ranked: list[tuple[tuple[int, int, str], Recommendation]], limit: int
) -> list[Recommendation]:
    """Spread picks across categories first, then fill by rank."""
    chosen: list[Recommendation] = []
    seen: set[str] = set()
    for _, rec in ranked:
        if rec.pair_category not in seen:
            chosen.append(rec)
            seen.add(rec.pair_category)
    for _, rec in ranked:
        if rec not in chosen:
            chosen.append(rec)
    return chosen[:limit]
