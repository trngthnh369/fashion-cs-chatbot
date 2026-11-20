"""Catalog read tools against the seeded database: product, stock, price, shipping,
size, stores and recommendations, plus a schema check on a sample of entities.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.data.dataset import Dataset, parse_utc
from fashioncs.db.models import Stock
from fashioncs.tools import REGISTRY
from fashioncs.tools.base import (
    Err,
    ErrorCode,
    Ok,
    Schema,
    Tool,
    ToolContext,
    ToolKind,
    ToolResult,
    ok,
)
from fashioncs.tools.price import GetPriceInput, get_price
from fashioncs.tools.product import GetProductInput, get_product
from fashioncs.tools.recommendations import RecommendationsInput, get_recommendations
from fashioncs.tools.shipping import ShippingQuoteInput, get_shipping_quote
from fashioncs.tools.size import RecommendSizeInput, recommend_size
from fashioncs.tools.stock import CheckStockInput, StockStatus, check_stock
from fashioncs.tools.stores import StoreInfoInput, get_store_info
from tool_support import ContextFactory

pytestmark = pytest.mark.integration

NOBODY = "9999999999999999"  # a caller with no customer record
# A full synthetic phone number: never in a catalog output.
PHONE_LIKE = re.compile(r"0100[0-9]{6}")


def _ok[T: Any](result: ToolResult[T]) -> T:
    assert isinstance(result, Ok), result
    return result.data


def _err(result: ToolResult[Any]) -> Err:
    assert isinstance(result, Err), result
    return result


def _first(rows: list[dict[str, Any]], **match: Any) -> dict[str, Any]:
    return next(r for r in rows if all(r[k] == v for k, v in match.items()))


# --- get_product --------------------------------------------------------------------


async def test_product_by_style_code_lists_its_variants(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    style = dataset.tables["styles"][0]

    info = _ok(
        await get_product(GetProductInput(style_code=style["style_code"]), make_ctx())
    )

    expected = {
        v["sku"]
        for v in dataset.tables["variants"]
        if v["style_code"] == style["style_code"]
    }
    assert {v.sku for v in info.variants} == expected
    assert info.name == style["name"]
    assert info.size_chart_id is not None


async def test_product_by_sku_and_lower_case(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    variant = dataset.tables["variants"][0]

    info = _ok(
        await get_product(GetProductInput(sku=variant["sku"].lower()), make_ctx())
    )

    assert info.style_code == variant["style_code"]


async def test_a_near_code_is_ambiguous_with_candidates(
    make_ctx: ContextFactory,
) -> None:
    err = _err(await get_product(GetProductInput(style_code="SM01"), make_ctx()))

    assert err.code is ErrorCode.AMBIGUOUS
    assert 1 <= len(err.candidates) <= 3


async def test_an_unknown_code_is_not_found(make_ctx: ContextFactory) -> None:
    err = _err(await get_product(GetProductInput(style_code="ZZZZZZZZ"), make_ctx()))

    assert err.code is ErrorCode.NOT_FOUND


async def test_style_and_sku_together_are_invalid(make_ctx: ContextFactory) -> None:
    result = await REGISTRY["get_product"].call_raw(
        {"style_code": "SM001", "sku": "SM001-BLK-M"}, make_ctx()
    )

    assert _err(result).code is ErrorCode.INVALID_INPUT


async def test_accessories_have_no_size_chart(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    style = _first(dataset.tables["styles"], category_code="AC")

    info = _ok(
        await get_product(GetProductInput(style_code=style["style_code"]), make_ctx())
    )

    assert info.size_chart_id is None


# --- check_stock --------------------------------------------------------------------


async def test_stock_status_hides_large_quantities(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    row = next(
        s
        for s in dataset.tables["stock"]
        if s["qty"] > 5 and s["location_code"] != "ONLINE_WH"
    )

    info = _ok(
        await check_stock(
            CheckStockInput(sku=row["sku"], location=row["location_code"]), make_ctx()
        )
    )

    (place,) = info.by_location
    assert place.status is StockStatus.IN_STOCK
    assert place.qty is None


async def test_zero_and_low_stock(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    row = next(s for s in dataset.tables["stock"] if s["location_code"] == "HN01")
    try:
        await _set_stock(seeded_engine, row["sku"], "HN01", 2)
        low = _ok(
            await check_stock(
                CheckStockInput(sku=row["sku"], location="HN01"), make_ctx()
            )
        )
        await _set_stock(seeded_engine, row["sku"], "HN01", 0)
        out = _ok(
            await check_stock(
                CheckStockInput(sku=row["sku"], location="HN01"), make_ctx()
            )
        )
    finally:
        await _set_stock(seeded_engine, row["sku"], "HN01", row["qty"])

    assert (low.by_location[0].status, low.by_location[0].qty) == (StockStatus.LOW, 2)
    assert (out.by_location[0].status, out.by_location[0].qty) == (
        StockStatus.OUT,
        None,
    )


async def test_stock_lists_every_store_and_the_online_status(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    sku = dataset.tables["variants"][0]["sku"]

    result = await check_stock(CheckStockInput(sku=sku), make_ctx())

    info = _ok(result)
    assert {p.location for p in info.by_location} == {"HN01", "HCM01", "DN01"}
    assert isinstance(result, Ok)
    assert result.as_of.tzinfo is not None


async def test_stock_errors(make_ctx: ContextFactory, dataset: Dataset) -> None:
    sku = dataset.tables["variants"][0]["sku"]

    unknown_sku = await check_stock(CheckStockInput(sku="NOPE-1"), make_ctx())
    unknown_place = await check_stock(
        CheckStockInput(sku=sku, location="MOON1"), make_ctx()
    )

    assert _err(unknown_sku).code is ErrorCode.NOT_FOUND
    assert _err(unknown_place).code is ErrorCode.INVALID_INPUT


async def _set_stock(engine: AsyncEngine, sku: str, location: str, qty: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            update(Stock)
            .where(Stock.sku == sku, Stock.location_code == location)
            .values(qty=qty)
        )


# --- get_price ----------------------------------------------------------------------


def _sku_in(dataset: Dataset, category: str) -> str:
    style = _first(dataset.tables["styles"], category_code=category, active=True)
    return _first(dataset.tables["variants"], style_code=style["style_code"])["sku"]


async def test_a_sale_price_names_its_promotion_and_end(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    sku = _sku_in(dataset, "KN")  # P-WINTER26 / P-KNIT10 run on 2026-11-20

    info = _ok(await get_price(GetPriceInput(sku=sku), make_ctx(psid=NOBODY)))

    assert info.final_price < info.list_price
    assert len(info.promotions) == 1
    assert info.tier_applied is None
    assert info.valid_until is not None


async def test_a_tier_discount_needs_the_verified_customer(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    sku = _sku_in(dataset, "SM")

    member = _ok(await get_price(GetPriceInput(sku=sku), make_ctx(psid=NOBODY)))
    silver = _ok(await get_price(GetPriceInput(sku=sku), make_ctx()))

    assert silver.tier_applied == "silver"
    assert silver.final_price < member.final_price


async def test_a_bundle_counts_units_of_one_line(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    sku = _sku_in(dataset, "PL")  # P-POLO2

    one = _ok(await get_price(GetPriceInput(sku=sku, qty=1), make_ctx(psid=NOBODY)))
    two = _ok(await get_price(GetPriceInput(sku=sku, qty=2), make_ctx(psid=NOBODY)))

    assert one.promotions == ()
    assert two.final_price < one.final_price


async def test_price_at_a_past_instant_and_before_any_price(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    sku = _sku_in(dataset, "QT")
    during_1111 = datetime(2026, 11, 9, 5, tzinfo=UTC)

    sale = _ok(
        await get_price(GetPriceInput(sku=sku, at=during_1111), make_ctx(psid=NOBODY))
    )
    ancient = await get_price(
        GetPriceInput(sku=sku, at=datetime(2000, 1, 1, tzinfo=UTC)), make_ctx()
    )

    assert {p.promo_id for p in sale.promotions} == {"P-1111"}
    assert sale.valid_until == parse_utc("2026-11-11T17:00:00Z")
    assert _err(ancient).code is ErrorCode.NOT_FOUND


async def test_price_of_an_unknown_sku(make_ctx: ContextFactory) -> None:
    assert (
        _err(await get_price(GetPriceInput(sku="NOPE-1"), make_ctx())).code
        is ErrorCode.NOT_FOUND
    )


# --- get_shipping_quote -------------------------------------------------------------


@pytest.mark.parametrize(
    ("city", "method", "subtotal", "fee", "free", "rule"),
    [
        ("ha noi", "standard", 300_000, 25_000, False, "SHR-HN-STD"),
        ("Hà Nội", "standard", 500_000, 0, True, "SHR-HN-STD"),
        ("Sài Gòn", "express", 900_000, 40_000, False, "SHR-HCM-EXP"),
        ("Cần Thơ", "standard", 100_000, 35_000, False, "SHR-ANY-STD"),
    ],
)
async def test_shipping_quotes(
    make_ctx: ContextFactory,
    city: str,
    method: str,
    subtotal: int,
    fee: int,
    free: bool,
    rule: str,
) -> None:
    ctx = make_ctx()

    info = _ok(
        await get_shipping_quote(
            ShippingQuoteInput(
                city=city, ward="Phường X", method=method, subtotal=subtotal
            ),  # type: ignore[arg-type]
            ctx,
        )
    )

    assert (info.fee, info.free_shipping_applied, info.rule_id) == (fee, free, rule)
    assert info.free_shipping_threshold == 500_000
    assert info.snapshot_id == ctx.policy.snapshot_id


async def test_express_is_not_offered_everywhere(make_ctx: ContextFactory) -> None:
    result = await get_shipping_quote(
        ShippingQuoteInput(city="Đà Nẵng", method="express", subtotal=1),  # type: ignore[arg-type]
        make_ctx(),
    )

    assert _err(result).code is ErrorCode.NOT_FOUND


async def test_a_district_field_is_rejected(make_ctx: ContextFactory) -> None:
    result = await REGISTRY["get_shipping_quote"].call_raw(
        {"city": "Hà Nội", "district": "Quận 1", "method": "standard", "subtotal": 1},
        make_ctx(),
    )

    assert _err(result).code is ErrorCode.INVALID_INPUT


# --- recommend_size -----------------------------------------------------------------


async def test_size_with_measurements(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    style = _first(dataset.tables["styles"], category_code="SM", gender="men")

    info = _ok(
        await recommend_size(
            RecommendSizeInput(
                style_code=style["style_code"], height_cm=160, weight_kg=50
            ),
            make_ctx(),
        )
    )

    assert info.status == "recommended"
    assert info.size == "S"
    assert set(info.measurements) == {info.size, *info.alternatives}


async def test_size_needs_two_signals(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    style = _first(dataset.tables["styles"], category_code="SM", gender="men")

    info = _ok(
        await recommend_size(
            RecommendSizeInput(style_code=style["style_code"], height_cm=170),
            make_ctx(),
        )
    )

    assert info.status == "needs_more_info"
    assert info.size is None
    assert "weight_kg" in info.needs_more_info


async def test_accessories_are_one_size(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    style = _first(dataset.tables["styles"], category_code="AC")

    info = _ok(
        await recommend_size(
            RecommendSizeInput(style_code=style["style_code"]), make_ctx()
        )
    )

    assert (info.size, info.reason) == ("F", "one_size")


async def test_size_of_an_unknown_style(make_ctx: ContextFactory) -> None:
    result = await recommend_size(RecommendSizeInput(style_code="ZZ999"), make_ctx())

    assert _err(result).code is ErrorCode.NOT_FOUND


# --- get_store_info -----------------------------------------------------------------


async def test_stores_by_city_alias_and_by_id(make_ctx: ContextFactory) -> None:
    by_city = _ok(await get_store_info(StoreInfoInput(city="sai gon"), make_ctx()))
    by_id = _ok(await get_store_info(StoreInfoInput(store_id="hn01"), make_ctx()))
    every = _ok(await get_store_info(StoreInfoInput(), make_ctx()))
    nowhere = _ok(await get_store_info(StoreInfoInput(city="Cần Thơ"), make_ctx()))

    assert [s.store_id for s in by_city.stores] == ["HCM01"]
    assert [s.store_id for s in by_id.stores] == ["HN01"]
    assert len(every.stores) == 3  # the online warehouse is not a store
    assert nowhere.stores == ()


async def test_unknown_store(make_ctx: ContextFactory) -> None:
    result = await get_store_info(StoreInfoInput(store_id="XX99"), make_ctx())

    assert _err(result).code is ErrorCode.NOT_FOUND


# --- get_recommendations ------------------------------------------------------------


async def test_recommendations_pair_and_are_in_stock(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    anchor = _first(dataset.tables["styles"], category_code="SM", active=True)

    info = _ok(
        await get_recommendations(
            RecommendationsInput(style_code=anchor["style_code"], size="M"), make_ctx()
        )
    )

    assert 1 <= len(info.items) <= 3
    styles = {s["style_code"]: s for s in dataset.tables["styles"]}
    in_stock = {s["sku"] for s in dataset.tables["stock"] if s["qty"] > 0}
    letter_lines = {"SM", "PL", "BZ", "KN", "OT"}  # the shirt's size line ("top")
    for item in info.items:
        style = styles[item.style_code]
        assert style["active"]
        assert style["category_code"] in ("QT", "JN", "CV", "BZ")
        sizes_in_stock = {
            v["size"]
            for v in dataset.tables["variants"]
            if v["style_code"] == item.style_code and v["sku"] in in_stock
        }
        same_line = style["category_code"] in letter_lines
        assert item.in_stock_in_size is same_line
        assert "M" in sizes_in_stock if same_line else sizes_in_stock
    assert len({i.pair_category for i in info.items}) == len(info.items)


async def test_recommendations_for_an_unknown_style(make_ctx: ContextFactory) -> None:
    result = await get_recommendations(
        RecommendationsInput(style_code="ZZ999"), make_ctx()
    )

    assert _err(result).code is ErrorCode.NOT_FOUND


# --- schema check on a sample of seeded entities -------------------------------------


async def test_outputs_validate_for_a_sample_of_entities(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    ctx = make_ctx()
    variants = dataset.tables["variants"][::25]
    for variant in variants:
        for tool_name, args in (
            ("get_product", {"sku": variant["sku"]}),
            ("check_stock", {"sku": variant["sku"]}),
            ("get_price", {"sku": variant["sku"]}),
            (
                "recommend_size",
                {
                    "style_code": variant["style_code"],
                    "height_cm": 165,
                    "weight_kg": 58,
                },
            ),
            ("get_recommendations", {"style_code": variant["style_code"]}),
        ):
            spec = REGISTRY[tool_name]
            data = _ok(await spec.call_raw(args, ctx))
            # What the engine serialises must parse back under the strict schema.
            wire = data.model_dump_json()
            assert spec.output_model.model_validate_json(wire) == data
            assert not PHONE_LIKE.search(wire), (tool_name, wire)


# --- store failures through the real driver ------------------------------------------


class _Pid(Schema):
    pass


class _Value(Schema):
    value: int


async def test_a_terminated_connection_is_a_retryable_outage(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    killed: list[int] = []

    async def kill_then_query(inp: _Pid, ctx: ToolContext) -> Ok[_Value]:
        async with ctx.sessions() as session:
            pid = int(await session.scalar(text("SELECT pg_backend_pid()")) or 0)
            if not killed:
                killed.append(pid)
                async with seeded_engine.connect() as other:
                    await other.execute(
                        text("SELECT pg_terminate_backend(:pid)"), {"pid": pid}
                    )
                await session.scalar(text("SELECT 1"))
        return ok(_Value(value=pid), ctx, "test")

    probe = Tool("probe", ToolKind.READ, _Pid, _Value, kill_then_query)
    ctx = make_ctx()

    result = await probe(_Pid(), ctx)

    assert isinstance(result, Ok), result  # the read was retried on a new connection
    assert ctx.trace.calls[-1].attempts == 2  # type: ignore[attr-defined]
