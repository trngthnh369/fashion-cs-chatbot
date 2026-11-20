"""What a flow returns and the tool gateway every flow calls through.

``RegistryTools`` is the real gateway: the registered tools with their authz,
timeouts and hash-only traces. ``TurnCache`` wraps a gateway for one turn: reads
are pinned to the turn's snapshot, so two flows asking for the same product or
price in one turn (price and stock together) share one call instead of two.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from fashioncs.engine.memory import Focus
from fashioncs.engine.render import Segment
from fashioncs.engine.routing import Flow
from fashioncs.engine.understanding import Understanding
from fashioncs.tools.base import Schema, ToolContext, ToolResult
from fashioncs.tools.order_status import (
    OrderStatus,
    OrderStatusInput,
    get_order_status,
)
from fashioncs.tools.ports import (
    PolicyQuery,
    PolicyResult,
    SearchInput,
    SearchResult,
    lookup_policy,
    search_products,
)
from fashioncs.tools.price import GetPriceInput, PriceInfo, get_price
from fashioncs.tools.product import GetProductInput, ProductInfo, get_product
from fashioncs.tools.size import RecommendSizeInput, SizeRecommendation, recommend_size
from fashioncs.tools.stock import CheckStockInput, StockInfo, check_stock

FlowStatus = Literal["answered", "asked", "unavailable"]


@dataclass(frozen=True, slots=True)
class FlowResult:
    flow: Flow
    segments: tuple[Segment, ...]
    status: FlowStatus
    focus: Focus | None = None  # the product this flow resolved, if any
    # The message named a product that could not be resolved: the old focus
    # is not what the customer is talking about any more.
    drop_focus: bool = False


class ToolGateway(Protocol):
    """The read tools the built flows use; one context per turn behind it."""

    async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]: ...

    async def lookup_policy(self, inp: PolicyQuery) -> ToolResult[PolicyResult]: ...

    async def get_product(self, inp: GetProductInput) -> ToolResult[ProductInfo]: ...

    async def get_price(self, inp: GetPriceInput) -> ToolResult[PriceInfo]: ...

    async def check_stock(self, inp: CheckStockInput) -> ToolResult[StockInfo]: ...

    async def recommend_size(
        self, inp: RecommendSizeInput
    ) -> ToolResult[SizeRecommendation]: ...

    async def get_order_status(
        self, inp: OrderStatusInput
    ) -> ToolResult[OrderStatus]: ...


@dataclass(frozen=True, slots=True)
class RegistryTools:
    """The real gateway: the registered tools, with their authz, timeouts, traces."""

    ctx: ToolContext

    async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]:
        return await search_products(inp, self.ctx)

    async def lookup_policy(self, inp: PolicyQuery) -> ToolResult[PolicyResult]:
        return await lookup_policy(inp, self.ctx)

    async def get_product(self, inp: GetProductInput) -> ToolResult[ProductInfo]:
        return await get_product(inp, self.ctx)

    async def get_price(self, inp: GetPriceInput) -> ToolResult[PriceInfo]:
        return await get_price(inp, self.ctx)

    async def check_stock(self, inp: CheckStockInput) -> ToolResult[StockInfo]:
        return await check_stock(inp, self.ctx)

    async def recommend_size(
        self, inp: RecommendSizeInput
    ) -> ToolResult[SizeRecommendation]:
        return await recommend_size(inp, self.ctx)

    async def get_order_status(self, inp: OrderStatusInput) -> ToolResult[OrderStatus]:
        return await get_order_status(inp, self.ctx)


@dataclass
class TurnCache:
    """One turn's view of a gateway: identical read inputs share one call.

    Only reads go through a gateway, and a turn reads one pinned snapshot, so a
    repeated input has the same answer; an error is cached too, so a failing tool
    is not hit twice in one turn. ``get_order_status`` is never cached: each call
    is a verification attempt the tool must count.
    """

    tools: ToolGateway
    _seen: dict[tuple[str, Schema], Any] = field(default_factory=dict)

    async def _once(
        self, name: str, inp: Schema, call: Callable[[], Awaitable[Any]]
    ) -> Any:
        key = (name, inp)
        if key not in self._seen:
            self._seen[key] = await call()
        return self._seen[key]

    async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]:
        result: ToolResult[SearchResult] = await self._once(
            "search_products", inp, lambda: self.tools.search_products(inp)
        )
        return result

    async def lookup_policy(self, inp: PolicyQuery) -> ToolResult[PolicyResult]:
        result: ToolResult[PolicyResult] = await self._once(
            "lookup_policy", inp, lambda: self.tools.lookup_policy(inp)
        )
        return result

    async def get_product(self, inp: GetProductInput) -> ToolResult[ProductInfo]:
        result: ToolResult[ProductInfo] = await self._once(
            "get_product", inp, lambda: self.tools.get_product(inp)
        )
        return result

    async def get_price(self, inp: GetPriceInput) -> ToolResult[PriceInfo]:
        result: ToolResult[PriceInfo] = await self._once(
            "get_price", inp, lambda: self.tools.get_price(inp)
        )
        return result

    async def check_stock(self, inp: CheckStockInput) -> ToolResult[StockInfo]:
        result: ToolResult[StockInfo] = await self._once(
            "check_stock", inp, lambda: self.tools.check_stock(inp)
        )
        return result

    async def recommend_size(
        self, inp: RecommendSizeInput
    ) -> ToolResult[SizeRecommendation]:
        result: ToolResult[SizeRecommendation] = await self._once(
            "recommend_size", inp, lambda: self.tools.recommend_size(inp)
        )
        return result

    async def get_order_status(self, inp: OrderStatusInput) -> ToolResult[OrderStatus]:
        return await self.tools.get_order_status(inp)


FlowNode = Callable[[Understanding, ToolGateway, Focus | None], Awaitable[FlowResult]]
