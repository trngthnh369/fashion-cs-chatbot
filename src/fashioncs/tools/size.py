"""``recommend_size``: a size from the style's fit bands, with chart measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db import catalog as repo
from fashioncs.db.models import SizeChart, SizeFitRule
from fashioncs.domain.sizing import (
    FitBand,
    FitPref,
    NeedsMoreInfo,
    recommend,
)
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

ONE_SIZE_LINE = "accessory"


class RecommendSizeInput(Schema):
    style_code: Code
    height_cm: int | None = Field(default=None, ge=100, le=220)
    weight_kg: int | None = Field(default=None, ge=25, le=200)
    fit_pref: FitPref | None = None
    usual_size: SizeCode | None = None


class Measurement(Schema):
    chest: int | None
    waist: int
    hip: int
    length: int


class SizeRecommendation(Schema):
    status: Literal["recommended", "needs_more_info"]
    size: str | None = None
    confidence: str | None = None
    alternatives: tuple[str, ...] = ()
    reason: str | None = None
    measurements: dict[str, Measurement] = Field(default_factory=dict)
    needs_more_info: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _SizeData:
    sizes: frozenset[str]
    size_line: str
    rules: list[SizeFitRule]
    charts: dict[str, SizeChart]


async def _load(session: AsyncSession, style_code: str) -> _SizeData:
    style = await repo.get_style(session, style_code)
    if style is None:
        raise ToolError(ErrorCode.NOT_FOUND, "no such product")
    category = await repo.get_category(session, style.category_code)
    if category is None:
        raise ToolError(ErrorCode.UNAVAILABLE, "catalog is inconsistent")
    sizes = frozenset(v.size for v in await repo.variants_of(session, style_code))
    if category.size_line == ONE_SIZE_LINE:
        return _SizeData(sizes, category.size_line, [], {})
    return _SizeData(
        sizes,
        category.size_line,
        await repo.fit_bands(session, style.gender, category.size_line),
        await repo.size_charts(session, style.gender, category.size_line),
    )


def _bands(data: _SizeData) -> list[FitBand]:
    """The style's sizes as fit bands, smallest first (by height range)."""
    if data.size_line == ONE_SIZE_LINE or len(data.sizes) == 1:
        # One size: no body signal can change the answer, so no ranges are needed.
        return [FitBand(s, 0, 0, 0, 0) for s in sorted(data.sizes)]
    bands = [
        FitBand(
            r.size, r.height_min_cm, r.height_max_cm, r.weight_min_kg, r.weight_max_kg
        )
        for r in data.rules
        if r.size in data.sizes
    ]
    return sorted(bands, key=lambda b: (b.height_min, b.weight_min))


def _measurements(data: _SizeData, sizes: tuple[str, ...]) -> dict[str, Measurement]:
    return {
        size: Measurement(
            chest=chart.chest_cm,
            waist=chart.waist_cm,
            hip=chart.hip_cm,
            length=chart.length_cm,
        )
        for size in sizes
        if (chart := data.charts.get(size)) is not None
    }


# Height and weight are body measurements: a hash of a few hundred values each is
# reversible, so they stay out of the trace hash.
@tool(
    "recommend_size",
    ToolKind.READ,
    RecommendSizeInput,
    SizeRecommendation,
    secret_fields=frozenset({"height_cm", "weight_kg"}),
)
async def recommend_size(
    inp: RecommendSizeInput, ctx: ToolContext
) -> Ok[SizeRecommendation]:
    async with ctx.sessions() as session:
        data = await _load(session, inp.style_code)
    bands = _bands(data)
    if not bands:
        raise ToolError(ErrorCode.UNAVAILABLE, "no fit bands for this product")
    advice = recommend(
        bands,
        height_cm=inp.height_cm,
        weight_kg=inp.weight_kg,
        usual_size=inp.usual_size,
        fit_pref=inp.fit_pref,
    )
    if isinstance(advice, NeedsMoreInfo):
        result = SizeRecommendation(
            status="needs_more_info", needs_more_info=advice.fields
        )
        return ok(result, ctx, "size_fit_rules")
    result = SizeRecommendation(
        status="recommended",
        size=advice.size,
        confidence=advice.confidence.value,
        alternatives=advice.alternatives,
        reason=advice.reason.value,
        measurements=_measurements(data, (advice.size, *advice.alternatives)),
    )
    return ok(result, ctx, "size_fit_rules+size_charts")
