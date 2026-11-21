"""The controller over the real tools on the seeded world (keyless: ``FakeLLM``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fashioncs.engine.controller import Controller, TurnInput
from fashioncs.engine.gateway import RegistryTools
from fashioncs.engine.render import Ask, AskKind, vnd
from fashioncs.engine.service_claims import OrderClaim, SizeClaim, StockClaim
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.fake import FakeLLM
from fashioncs.tools.base import Ok, ToolContext
from fashioncs.tools.price import GetPriceInput, get_price
from fashioncs.tools.stock import CheckStockInput, StockStatus, check_stock
from tool_support import ContextFactory

pytestmark = pytest.mark.integration

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[2] / "knowledge" / "teencode.yaml"
)


async def test_an_unaccented_price_question_shows_sale_and_list_price(
    make_ctx: ContextFactory,
) -> None:
    # OT007 lists at 989k and is on the winter promotion on the world's "now".
    ctx = make_ctx()
    typed = "ao khoac chan bong size M"
    llm = FakeLLM(
        script=[
            UnderstandingOutput(
                intents=[IntentScore(name=Intent.PRODUCT_INFO, confidence=0.9)],
                entities=EntitiesOutput(size="M"),
                normalized_query="áo khoác chần bông size M",
                language="vi",
                address_form="unknown",
                sentiment="neutral",
                injection_suspected=False,
            )
        ]
    )
    engine = Controller(llm=llm, tools=RegistryTools(ctx), teencode=TEENCODE)

    outcome = await engine.handle(TurnInput(typed))

    price = await get_price(GetPriceInput(sku="OT007-BLK-M"), ctx)
    assert isinstance(price, Ok)
    assert price.data.final_price < price.data.list_price
    assert outcome.reply is not None
    assert outcome.reply.startswith("Dạ Áo khoác chần bông size M đang có giá")
    assert vnd(price.data.final_price, "vi") in outcome.reply
    assert f"giá gốc {vnd(price.data.list_price, 'vi')}" in outcome.reply
    assert [c.tool for c in ctx.trace.calls][:3] == [  # type: ignore[attr-defined]
        "search_products",
        "get_product",
        "get_price",
    ]


def _said(*intents: tuple[Intent, float], **entities: object) -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=n, confidence=c) for n, c in intents],
        entities=EntitiesOutput(**entities),  # type: ignore[arg-type]
        normalized_query=None,
        language="vi",
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
    )


def _engine(ctx: ToolContext, *script: UnderstandingOutput) -> Controller:
    llm = FakeLLM(script=list(script))
    return Controller(llm=llm, tools=RegistryTools(ctx), teencode=TEENCODE)


async def test_stock_on_the_seeded_world_matches_check_stock(
    make_ctx: ContextFactory,
) -> None:
    ctx = make_ctx()
    engine = _engine(ctx, _said((Intent.STOCK_CHECK, 0.9), size="M"))

    outcome = await engine.handle(TurnInput("ao khoac chan bong size M con khong"))

    stock = await check_stock(CheckStockInput(sku="OT007-BLK-M"), ctx)
    assert isinstance(stock, Ok)
    (claim,) = outcome.segments
    assert isinstance(claim, StockClaim)
    assert claim.online is stock.data.online_status
    assert set(claim.stores) == {
        s.name for s in stock.data.by_location if s.status is not StockStatus.OUT
    }


async def test_size_advice_on_the_seeded_world(make_ctx: ContextFactory) -> None:
    engine = _engine(
        make_ctx(),
        _said((Intent.SIZE_ADVICE, 0.9), height_cm=170, weight_kg=65),
    )

    outcome = await engine.handle(TurnInput("ao khoac chan bong cao 170cm 65kg"))

    (claim,) = outcome.segments
    assert isinstance(claim, SizeClaim)
    assert claim.size in {"S", "M", "L", "XL"}
    assert claim.measurements  # chart values come from the size chart


async def test_the_owner_sees_their_order_and_a_stranger_is_asked_to_verify(
    make_ctx: ContextFactory,
) -> None:
    said = _said((Intent.ORDER_STATUS, 0.9), order_id="LS-90003")

    owner = await _engine(make_ctx(), said).handle(TurnInput("don LS-90003 toi dau"))
    stranger = await _engine(make_ctx(psid="1111111111111111"), said).handle(
        TurnInput("don LS-90003 toi dau")
    )

    (claim,) = owner.segments
    assert isinstance(claim, OrderClaim)
    assert claim.order_id == "LS-90003"
    assert stranger.segments == (Ask(AskKind.PHONE_LAST4),)
