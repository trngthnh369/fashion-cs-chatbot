"""``get_product``: one style with its variants, by style code or SKU."""

from __future__ import annotations

import difflib
from typing import Self

from pydantic import model_validator

from fashioncs.db import catalog as repo
from fashioncs.db.models import Style
from fashioncs.tools.base import (
    Candidate,
    ErrorCode,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ok,
    tool,
)
from fashioncs.tools.fields import Code

MAX_CANDIDATES = 3
NEAR_MATCH_CUTOFF = 0.6


class GetProductInput(Schema):
    style_code: Code | None = None
    sku: Code | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.style_code is None) == (self.sku is None):
            raise ValueError("give exactly one of style_code or sku")
        return self


class VariantInfo(Schema):
    sku: str
    size: str
    color_code: str
    color: str


class ProductInfo(Schema):
    style_code: str
    name: str
    category: str
    category_name: str
    gender: str
    material: str
    fit: str
    care: str
    size_chart_id: str | None
    active: bool
    variants: tuple[VariantInfo, ...]


def size_chart_id(gender: str, size_line: str) -> str | None:
    """Accessories are one size and have no chart."""
    return None if size_line == "accessory" else f"{gender}-{size_line}"


def _near(code: str, known: list[str]) -> list[str]:
    return difflib.get_close_matches(code, known, MAX_CANDIDATES, NEAR_MATCH_CUTOFF)


@tool("get_product", ToolKind.READ, GetProductInput, ProductInfo)
async def get_product(inp: GetProductInput, ctx: ToolContext) -> Ok[ProductInfo]:
    async with ctx.sessions() as session:
        style: Style | None
        if inp.sku is not None:
            variant = await repo.get_variant(session, inp.sku)
            style = (
                await repo.get_style(session, variant.style_code) if variant else None
            )
            known = None if style else await repo.all_skus(session)
            wanted = inp.sku
        else:
            wanted = inp.style_code or ""  # set: the validator requires exactly one
            style = await repo.get_style(session, wanted)
            known = None if style else await repo.all_style_codes(session)
        if style is None:
            near = _near(wanted, known or [])
            if near:
                raise ToolError(
                    ErrorCode.AMBIGUOUS,
                    "no exact match; close codes exist",
                    candidates=[Candidate(id=c, label=c) for c in near],
                )
            raise ToolError(ErrorCode.NOT_FOUND, "no such product")
        category = await repo.get_category(session, style.category_code)
        variants = await repo.variants_of(session, style.style_code)
    if category is None:
        raise ToolError(ErrorCode.UNAVAILABLE, "catalog is inconsistent")
    info = ProductInfo(
        style_code=style.style_code,
        name=style.name,
        category=style.category_code,
        category_name=category.name_vi,
        gender=style.gender,
        material=style.material,
        fit=style.fit,
        care=style.care,
        size_chart_id=size_chart_id(style.gender, category.size_line),
        active=style.active,
        variants=tuple(
            VariantInfo(
                sku=v.sku, size=v.size, color_code=v.color_code, color=v.color_name
            )
            for v in variants
        ),
    )
    return ok(info, ctx, "catalog")
