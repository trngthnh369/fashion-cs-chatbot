"""The tools against the code oracle: hand-labelled boundaries and seeded samples.

The oracle (``fashioncs.eval.oracle``) is a second implementation over a SQLite
copy of the same generated world; the tools read the seeded Postgres. A
disagreement is a finding to adjudicate against the spec, never a reason to
align one side to the other. Samples are drawn with a fixed seed and kept small
(the suite's run time matters).
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset
from fashioncs.eval.oracle.facts import Oracle, OracleError
from fashioncs.eval.oracle.snapshot import instant
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.tools.base import Err, Ok, ToolResult
from fashioncs.tools.order_status import OrderStatusInput, get_order_status
from fashioncs.tools.price import GetPriceInput, get_price
from fashioncs.tools.returns import (
    ReturnItem,
    ReturnOutcome,
    ReturnReason,
    ReturnRequestInput,
    create_return_request,
)
from fashioncs.tools.shipping import ShippingQuoteInput, get_shipping_quote
from fashioncs.tools.stock import CheckStockInput, check_stock
from oracle_support import case_ids, load_cases
from tool_support import WORLD_NOW, ContextFactory, add_conversation

pytestmark = pytest.mark.integration

SEED = 20261122


def _rng() -> random.Random:
    """Seeded sampling for reproducible test inputs; nothing security-relevant."""
    return random.Random(SEED)  # noqa: S311


NOBODY = "9999999999999999"  # a caller with no customer record: no tier
CASES = load_cases()
SAMPLES = 40
ORDER_SAMPLES = 20
SUBTOTALS = (0, 499_999, 500_000, 2_000_000)
METHODS = ("standard", "express", "store_pickup")
OTHER_CITY = "Cần Thơ"
WORLD_START = datetime(2024, 12, 31, 17, 0, tzinfo=UTC)  # 2025-01-01 in Vietnam


@pytest.fixture
def oracle(dataset: Dataset, knowledge: KnowledgeBase, settings: Settings) -> Oracle:
    return Oracle(dataset.tables, knowledge, settings.stock_low_max)


def _ok[T](result: ToolResult[T]) -> T:
    assert isinstance(result, Ok), result
    return result.data


def _psid_of_tier(dataset: Dataset, tier: str | None) -> str:
    if tier is None:
        return NOBODY
    return next(
        c["messenger_psid"] for c in dataset.tables["customers"] if c["tier"] == tier
    )


def _owner_psid(dataset: Dataset, order_id: str) -> str:
    order = next(o for o in dataset.tables["orders"] if o["order_id"] == order_id)
    return next(
        c["messenger_psid"]
        for c in dataset.tables["customers"]
        if c["customer_id"] == order["customer_id"]
    )


def _instants(dataset: Dataset) -> list[datetime]:
    """Promotion edges (each side of every start and end) and the world's now,
    from the world's first day on (no policy revision covers earlier dates)."""
    out = [WORLD_NOW]
    for p in dataset.tables["promotions"]:
        for edge in (instant(p["valid_from"]), instant(p["valid_to"])):
            if edge is not None:
                out += [edge - timedelta(seconds=1), edge]
    return [at for at in out if at >= WORLD_START]


async def _tool_price(
    make_ctx: ContextFactory,
    dataset: Dataset,
    sku: str,
    at: datetime,
    tier: str | None,
    qty: int,
) -> tuple[int, int, list[str]] | None:
    ctx = make_ctx(psid=_psid_of_tier(dataset, tier), now=at)
    result = await get_price(GetPriceInput(sku=sku, at=at, qty=qty), ctx)
    if isinstance(result, Err):
        return None
    info = result.data
    return info.list_price, info.final_price, [p.promo_id for p in info.promotions]


# --- hand-labelled boundaries -------------------------------------------------------


@pytest.mark.parametrize("case_id", case_ids("price"))
async def test_get_price_on_the_boundaries(
    make_ctx: ContextFactory, dataset: Dataset, case_id: str
) -> None:
    c = next(c for c in CASES["price"] if c["id"] == case_id)

    got = await _tool_price(make_ctx, dataset, c["sku"], c["at"], c["tier"], c["qty"])

    assert got == (c["list"], c["final"], c["promos"])


@pytest.mark.parametrize("case_id", case_ids("shipping"))
async def test_get_shipping_quote_on_the_boundaries(
    make_ctx: ContextFactory, case_id: str
) -> None:
    c = next(c for c in CASES["shipping"] if c["id"] == case_id)
    inp = ShippingQuoteInput(city=c["city"], method=c["method"], subtotal=c["subtotal"])

    result = await get_shipping_quote(inp, make_ctx(now=c["at"]))

    if c["fee"] is None:
        assert isinstance(result, Err), result
    else:
        q = _ok(result)
        assert (q.fee, q.free_shipping_applied, q.rule_id) == (
            c["fee"],
            c["free"],
            c["rule"],
        )


async def _tool_return(
    make_ctx: ContextFactory,
    engine: AsyncEngine,
    dataset: Dataset,
    order_id: str,
    sku: str,
    at: datetime,
    conversation: str,
    *,
    used: bool = False,
    tags: bool = True,
    reason: ReturnReason = ReturnReason.SIZE_FIT,
) -> tuple[str, str | None, str | None]:
    ctx = make_ctx(
        psid=_owner_psid(dataset, order_id), now=at, conversation_id=conversation
    )
    await add_conversation(engine, ctx)
    item = ReturnItem(sku=sku, qty=1, used=used, tags_attached=tags)
    inp = ReturnRequestInput(order_id=order_id, items=(item,), reason=reason)
    data = _ok(await create_return_request(inp, ctx))
    return data.outcome.value, data.clause_id, data.reason_code


@pytest.mark.parametrize("case_id", case_ids("returns"))
async def test_create_return_request_on_the_boundaries(
    make_ctx: ContextFactory,
    seeded_engine: AsyncEngine,
    dataset: Dataset,
    oracle: Oracle,
    case_id: str,
) -> None:
    c = next(c for c in CASES["returns"] if c["id"] == case_id)
    sku = c["sku"] or oracle.lines(c["order"])[0]["sku"]

    why = ReturnReason.DEFECT if c.get("has_defect") else ReturnReason.SIZE_FIT
    outcome, clause, code = await _tool_return(
        make_ctx,
        seeded_engine,
        dataset,
        c["order"],
        sku,
        c["at"],
        f"conv-{case_id}",
        reason=why,
    )

    if c["outcome"] == "open":
        return  # the spec does not settle it: the owner's queue, compared on nothing
    assert outcome == c["outcome"]
    if outcome == ReturnOutcome.INELIGIBLE.value and not c.get("unsettled"):
        assert [clause, code] in c["reasons"]


# --- seeded samples -----------------------------------------------------------------


async def test_get_price_agrees_with_the_oracle_on_a_sample(
    make_ctx: ContextFactory, dataset: Dataset, oracle: Oracle
) -> None:
    rng = _rng()
    skus = [v["sku"] for v in dataset.tables["variants"]]
    instants = _instants(dataset)
    wrong = []
    for _ in range(SAMPLES):
        sku, at = rng.choice(skus), rng.choice(instants)
        tier, qty = rng.choice((None, "silver", "gold")), rng.choice((1, 2))
        try:
            p = oracle.price(sku, at, tier, qty)
            want: Any = (p.list_price, p.final_price, list(p.promo_ids))
        except OracleError:  # no list price in force: the tool must refuse too
            want = None
        got = await _tool_price(make_ctx, dataset, sku, at, tier, qty)
        if got != want:
            wrong.append((sku, at.isoformat(), tier, qty, got, want))

    assert wrong == []


async def test_get_shipping_quote_agrees_with_the_oracle_everywhere(
    make_ctx: ContextFactory, oracle: Oracle
) -> None:
    wrong: list[Any] = []
    for city in (*oracle.cities(), OTHER_CITY):
        for method in METHODS:
            for subtotal in SUBTOTALS:
                q = oracle.shipping(city, method, subtotal, WORLD_NOW)
                inp = ShippingQuoteInput(city=city, method=method, subtotal=subtotal)
                result = await get_shipping_quote(inp, make_ctx())
                got = (
                    None
                    if isinstance(result, Err)
                    else (
                        result.data.fee,
                        result.data.free_shipping_applied,
                        result.data.rule_id,
                    )
                )
                want = None if q is None else (q.fee, q.free_shipping, q.rule_id)
                if got != want:
                    wrong.append((city, method, subtotal, got, want))

    assert wrong == []


async def test_check_stock_agrees_with_the_oracle_on_a_sample(
    make_ctx: ContextFactory, dataset: Dataset, oracle: Oracle
) -> None:
    rng = _rng()
    skus = rng.sample([v["sku"] for v in dataset.tables["variants"]], SAMPLES)
    wrong = []
    for sku in skus:
        info = _ok(await check_stock(CheckStockInput(sku=sku), make_ctx()))
        levels = oracle.stock(sku)
        got = {s.location: s.status.value for s in info.by_location}
        got["online"] = info.online_status.value
        want = {k: v for k, v in levels.items() if k in got}
        want["online"] = levels["ONLINE_WH"]
        if got != want:
            wrong.append((sku, got, want))

    assert wrong == []


async def test_get_order_status_agrees_with_the_oracle_on_a_sample(
    make_ctx: ContextFactory, dataset: Dataset, oracle: Oracle
) -> None:
    rng = _rng()
    orders = rng.sample(dataset.tables["orders"], ORDER_SAMPLES)
    wrong = []
    for order in orders:
        ctx = make_ctx(psid=_owner_psid(dataset, order["order_id"]))
        info = _ok(
            await get_order_status(OrderStatusInput(order_id=order["order_id"]), ctx)
        )
        row = oracle.order(order["order_id"])
        assert row is not None
        got = (info.status, info.carrier, info.tracking_code)
        want = (row["status"], row["carrier"], row["tracking_code"])
        if got != want:
            wrong.append((order["order_id"], got, want))

    assert wrong == []


async def test_create_return_request_agrees_with_the_oracle_on_a_sample(
    make_ctx: ContextFactory,
    seeded_engine: AsyncEngine,
    dataset: Dataset,
    oracle: Oracle,
) -> None:
    rng = _rng()
    orders = rng.sample(dataset.tables["orders"], ORDER_SAMPLES)
    wrong = []
    spec_open: list[str] = []  # the owner's queue: compared on nothing
    for n, order in enumerate(orders):
        line = oracle.lines(order["order_id"])[0]
        start = instant(order["delivered_at"]) or instant(order["placed_at"])
        assert start is not None
        at = min(start + timedelta(days=rng.randint(0, 40), hours=3), WORLD_NOW)
        used, tags = rng.random() < 0.2, rng.random() > 0.2
        v = oracle.return_verdict(
            order["order_id"], line["sku"], at, used=used, tags_attached=tags
        )
        got = await _tool_return(
            make_ctx,
            seeded_engine,
            dataset,
            order["order_id"],
            line["sku"],
            at,
            f"conv-sample-{n}",
            used=used,
            tags=tags,
        )
        if v.outcome == "open":
            spec_open.append(order["status"])
            continue
        settled = v.unsettled is None
        agrees = got[0] == v.outcome and (
            v.outcome != "ineligible" or not settled or (got[1], got[2]) in v.reasons
        )
        if not agrees:
            wrong.append((order["order_id"], at.isoformat(), used, tags, got, v))

    assert wrong == []
    assert set(spec_open) <= {"returned"}
