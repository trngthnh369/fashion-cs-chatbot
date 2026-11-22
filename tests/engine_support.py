"""Test doubles shared by the engine tests (importable: tests/ is on the path)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from fashioncs.engine.controller import Controller
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.snapshot import PolicySnapshot
from fashioncs.knowledge.sources import Clause, PolicyRevision
from fashioncs.llm.fake import FakeLLM
from fashioncs.tools.base import Err, ErrorCode, Ok, ToolResult
from fashioncs.tools.draft_order import DraftOrderInput, DraftResult, DraftShipping
from fashioncs.tools.handoff import HandoffInput, HandoffResult
from fashioncs.tools.order_items import OrderItem, OrderItems, OrderItemsInput
from fashioncs.tools.order_status import OrderStatus, OrderStatusInput
from fashioncs.tools.ports import (
    Decision,
    PolicyClause,
    PolicyQuery,
    PolicyResult,
    SearchCandidate,
    SearchInput,
    SearchResult,
)
from fashioncs.tools.price import AppliedPromo, GetPriceInput, PriceInfo
from fashioncs.tools.product import GetProductInput, ProductInfo, VariantInfo
from fashioncs.tools.returns import (
    ReturnOutcome,
    ReturnRequestInput,
    ReturnRequestResult,
)
from fashioncs.tools.shipping import LeadTime, ShippingQuoteInfo, ShippingQuoteInput
from fashioncs.tools.size import Measurement, RecommendSizeInput, SizeRecommendation
from fashioncs.tools.stock import CheckStockInput, LocationStock, StockInfo, StockStatus

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[1] / "knowledge" / "teencode.yaml"
)
NOW = datetime(2026, 11, 20, 13, tzinfo=UTC)
JACKET = "Áo khoác chần bông"
BOMBER = "Áo khoác bomber"
SIZES = ("S", "M", "L", "XL")
LIST_PRICE = 989_000
SALE_PRICE = 791_000
PROMO = "Đông ấm giảm 20% len và áo khoác"


def output(*intents: tuple[Intent, float], **fields: Any) -> UnderstandingOutput:
    entities = fields.pop("entities", EntitiesOutput())
    base: dict[str, Any] = {
        "intents": [IntentScore(name=n, confidence=c) for n, c in intents],
        "entities": entities,
        "normalized_query": None,
        "language": "vi",
        "address_form": "unknown",
        "sentiment": "neutral",
        "injection_suspected": False,
    }
    return UnderstandingOutput(**{**base, **fields})


def ok_stub[T: BaseModel](data: T) -> Ok[T]:
    return Ok(data=data, as_of=NOW, source="stub")


def variants(colors: dict[str, str], sizes: tuple[str, ...]) -> tuple[VariantInfo, ...]:
    return tuple(
        VariantInfo(sku=f"OT007-{code}-{s}", size=s, color_code=code, color=name)
        for code, name in colors.items()
        for s in sizes
    )


BLACK_ONLY = variants({"BLK": "Đen"}, ("S", "M", "L"))
DOWN = Err(code=ErrorCode.UNAVAILABLE, retryable=True, message="down")


@dataclass
class RecordingTools:
    """A gateway that answers from canned data and records every call in order."""

    llm: FakeLLM
    calls: list[tuple[str, int, Any]] = field(default_factory=list)
    search_decision: Decision = Decision.ANSWER
    policy_decision: Decision = Decision.ANSWER
    fail_search: bool = False
    variants: tuple[VariantInfo, ...] = BLACK_ONLY
    # sku -> (list, final); anything else is the winter sale price
    prices: dict[str, tuple[int, int]] = field(default_factory=dict)
    failing_skus: frozenset[str] = frozenset()
    # sku -> (online status, {store name: status}); anything else is in stock online
    stock: dict[str, tuple[StockStatus, dict[str, StockStatus]]] = field(
        default_factory=dict
    )
    size_result: SizeRecommendation = field(
        default_factory=lambda: SizeRecommendation(
            status="recommended",
            size="M",
            confidence="high",
            alternatives=("L",),
            reason="all_signals_agree",
            measurements={
                "M": Measurement(chest=100, waist=90, hip=98, length=70),
                "L": Measurement(chest=104, waist=94, hip=102, length=72),
            },
        )
    )
    order: OrderStatus | Err = field(
        default_factory=lambda: OrderStatus(
            order_id="LS-90001",
            status="shipped",
            timeline=(),
            carrier="GHN",
            tracking_code="GHN123456",
            eta=date(2026, 11, 23),
        )
    )

    shipping_fee: int = 30_000
    unknown_cities: frozenset[str] = frozenset()
    items: OrderItems | Err = field(
        default_factory=lambda: OrderItems(
            order_id="LS-90001",
            status="delivered",
            items=(
                OrderItem(
                    sku="OT007-BLK-M", product=JACKET, size="M", color="Đen", qty=1
                ),
            ),
        )
    )

    def _seen(self, name: str, inp: Any) -> None:
        # How many model calls had happened when this tool was called.
        self.calls.append((name, len(self.llm.calls), inp))

    def inputs(self, name: str) -> list[Any]:
        return [inp for n, _, inp in self.calls if n == name]

    async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]:
        self._seen("search_products", inp)
        if self.fail_search:
            return DOWN
        candidates = (
            SearchCandidate(
                style_code="OT007", name=JACKET, score=0.9, match_reason="stub"
            ),
            SearchCandidate(
                style_code="OT002", name=BOMBER, score=0.8, match_reason="stub"
            ),
        )
        if self.search_decision is Decision.ABSTAIN:
            candidates = ()
        return ok_stub(
            SearchResult(candidates=candidates, decision=self.search_decision)
        )

    def policy_snapshot(self, day: date) -> PolicySnapshot:
        """The canned clause's revision, in force on any day (the check's source)."""
        clause = Clause(
            clause_id="RET-4.1",
            title="Hàng giảm giá",
            text="Sản phẩm giảm từ 30% trở lên không áp dụng đổi trả.",
            render_vi="Sản phẩm giảm từ 30% trở lên không áp dụng đổi trả.",
            render_en="Items discounted 30% or more cannot be returned.",
            depends_on=(),
            decision=None,
        )
        revision = PolicyRevision(
            doc_id="returns",
            title="Chính sách trả hàng",
            revision=2,
            effective_from=date(2026, 10, 1),
            effective_to=None,
            params={},
            clauses=(clause,),
            path="stub",
        )
        return PolicySnapshot("snap-1", day, (revision,), day, None)

    async def lookup_policy(self, inp: PolicyQuery) -> ToolResult[PolicyResult]:
        self._seen("lookup_policy", inp)
        clause = PolicyClause(
            clause_id="RET-4.1",
            doc_id="returns",
            revision=2,
            title="Hàng giảm giá",
            text="Sản phẩm giảm từ 30% trở lên không áp dụng đổi trả.",
            depends_on=(),
        )
        return ok_stub(
            PolicyResult(
                snapshot_id="snap-1",
                as_of=NOW.date(),
                clauses=(clause,),
                decision=self.policy_decision,
            )
        )

    async def get_product(self, inp: GetProductInput) -> ToolResult[ProductInfo]:
        self._seen("get_product", inp)
        return ok_stub(
            ProductInfo(
                style_code="OT007",
                name=JACKET,
                category="OT",
                category_name="Áo khoác",
                gender="unisex",
                material="polyester",
                fit="regular",
                care="giặt tay",
                size_chart_id="unisex-top",
                active=True,
                variants=self.variants,
            )
        )

    async def check_stock(self, inp: CheckStockInput) -> ToolResult[StockInfo]:
        self._seen("check_stock", inp)
        online, stores = self.stock.get(inp.sku, (StockStatus.IN_STOCK, {}))
        return ok_stub(
            StockInfo(
                sku=inp.sku,
                by_location=tuple(
                    LocationStock(location=f"S{n}", name=name, status=status, qty=None)
                    for n, (name, status) in enumerate(stores.items())
                ),
                online_status=online,
            )
        )

    async def recommend_size(
        self, inp: RecommendSizeInput
    ) -> ToolResult[SizeRecommendation]:
        self._seen("recommend_size", inp)
        return ok_stub(self.size_result)

    async def get_order_status(self, inp: OrderStatusInput) -> ToolResult[OrderStatus]:
        self._seen("get_order_status", inp)
        return self.order if isinstance(self.order, Err) else ok_stub(self.order)

    async def get_shipping_quote(
        self, inp: ShippingQuoteInput
    ) -> ToolResult[ShippingQuoteInfo]:
        self._seen("get_shipping_quote", inp)
        if inp.city in self.unknown_cities:
            return Err(code=ErrorCode.INVALID_INPUT, retryable=False, message="city")
        return ok_stub(
            ShippingQuoteInfo(
                fee=self.shipping_fee,
                free_shipping_applied=self.shipping_fee == 0,
                free_shipping_threshold=1_000_000,
                lead_time_days=LeadTime(min=1, max=3),
                rule_id="SHIP-HN",
                rule_city=inp.city,
                snapshot_id="snap-1",
            )
        )

    async def get_order_items(self, inp: OrderItemsInput) -> ToolResult[OrderItems]:
        self._seen("get_order_items", inp)
        return self.items if isinstance(self.items, Err) else ok_stub(self.items)

    async def model_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolResult[Any]:
        """The registry gate's behaviour: known reads only, arguments validated."""
        self._seen(f"model:{name}", dict(arguments))
        readers: dict[str, tuple[type[BaseModel], Any]] = {
            "search_products": (SearchInput, self.search_products),
            "get_product": (GetProductInput, self.get_product),
            "lookup_policy": (PolicyQuery, self.lookup_policy),
        }
        if name not in readers:
            return Err(code=ErrorCode.FORBIDDEN, retryable=False, message="no")
        schema, call = readers[name]
        try:
            inp = schema.model_validate(arguments)
        except ValueError:
            return Err(code=ErrorCode.INVALID_INPUT, retryable=False, message="bad")
        result: ToolResult[Any] = await call(inp)
        return result

    async def get_price(self, inp: GetPriceInput) -> ToolResult[PriceInfo]:
        self._seen("get_price", inp)
        if inp.sku in self.failing_skus:
            return DOWN
        listed, final = self.prices.get(inp.sku, (LIST_PRICE, SALE_PRICE))
        promos = (
            (AppliedPromo(promo_id="P-WINTER26", label=PROMO, discount=listed - final),)
            if final < listed
            else ()
        )
        return ok_stub(
            PriceInfo(
                sku=inp.sku,
                list_price=listed,
                promotions=promos,
                final_price=final,
                valid_until=None,
                tier_applied=None,
            )
        )


def controller(*script: Any) -> tuple[Controller, RecordingTools, FakeLLM]:
    llm = FakeLLM(script=list(script))
    tools = RecordingTools(llm)
    return Controller(llm=llm, tools=tools, teencode=TEENCODE), tools, llm


@dataclass
class FakeWrites:
    """Write tools that record every call; outcomes are set per test."""

    draft: DraftResult | Err | None = None
    ret: ReturnRequestResult | Err | None = None
    handoff: HandoffResult | Err | None = None
    calls: list[tuple[str, Any]] = field(default_factory=list)

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        self.calls.append(("create_draft_order", inp))
        result = self.draft or DraftResult(
            draft_id="DR-ABCDEF123456",
            lines=(),
            shipping=DraftShipping(
                method=inp.method, fee=0, rule_id="r", free_shipping_applied=True
            ),
            total=inp.confirmed_total,
            status="pending_staff_confirm",
        )
        return result if isinstance(result, Err) else ok_stub(result)

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        self.calls.append(("create_return_request", inp))
        result = self.ret or ReturnRequestResult(
            outcome=ReturnOutcome.ELIGIBLE, snapshot_id="snap-1", request_id="RR-1"
        )
        return result if isinstance(result, Err) else ok_stub(result)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        self.calls.append(("handoff_to_staff", inp))
        result = self.handoff or HandoffResult(ticket_id="TK-1", takeover=True)
        return result if isinstance(result, Err) else ok_stub(result)

    def names(self) -> list[str]:
        return [n for n, _ in self.calls]
