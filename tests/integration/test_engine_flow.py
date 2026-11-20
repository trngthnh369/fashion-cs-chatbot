"""The controller over the real tools on the seeded world (keyless: ``FakeLLM``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fashioncs.engine.controller import Controller, TurnInput
from fashioncs.engine.flows import RegistryTools
from fashioncs.engine.render import vnd
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.fake import FakeLLM
from fashioncs.tools.base import Ok
from fashioncs.tools.price import GetPriceInput, get_price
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
                accent_restored="áo khoác chần bông size M",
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
