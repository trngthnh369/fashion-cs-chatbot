"""What a flow returns and the tool gateway every flow calls through.

``RegistryTools`` is the real gateway: the registered tools with their authz,
timeouts and hash-only traces. ``TurnCache`` wraps a gateway for one turn: reads
are pinned to the turn's snapshot, so two flows asking for the same product or
price in one turn (price and stock together) share one call instead of two.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

from fashioncs.engine.drafts import CommitRequest, OrderDraft, ReturnDraft
from fashioncs.engine.memory import Focus, Memory
from fashioncs.engine.render import Segment
from fashioncs.engine.routing import Flow
from fashioncs.engine.understanding import Understanding
from fashioncs.knowledge.snapshot import PolicySnapshot, snapshot_at
from fashioncs.tools.base import Schema, ToolContext, ToolResult, call_from_model
from fashioncs.tools.draft_order import (
    DraftOrderInput,
    DraftResult,
    create_draft_order,
)
from fashioncs.tools.handoff import HandoffInput, HandoffResult, handoff_to_staff
from fashioncs.tools.order_items import (
    OrderItems,
    OrderItemsInput,
    get_order_items,
)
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
from fashioncs.tools.returns import (
    ReturnRequestInput,
    ReturnRequestResult,
    create_return_request,
)
from fashioncs.tools.shipping import (
    ShippingQuoteInfo,
    ShippingQuoteInput,
    get_shipping_quote,
)
from fashioncs.tools.size import RecommendSizeInput, SizeRecommendation, recommend_size
from fashioncs.tools.stock import CheckStockInput, StockInfo, check_stock

# "committing": the flow asks the runner to write (``commit``); only the runner
# writes, after saving its intent (engine/commit.py).
FlowStatus = Literal["answered", "asked", "unavailable", "committing"]


@dataclass(frozen=True, slots=True)
class FlowResult:
    flow: Flow
    segments: tuple[Segment, ...]
    status: FlowStatus
    focus: Focus | None = None  # the product this flow resolved, if any
    # The message named a product that could not be resolved: the old focus
    # is not what the customer is talking about any more.
    drop_focus: bool = False
    # Draft updates for the next memory; ``clear_*`` drops a finished draft.
    order: OrderDraft | None = None
    ret: ReturnDraft | None = None
    clear_order: bool = False
    clear_ret: bool = False
    commit: CommitRequest | None = None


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

    async def get_shipping_quote(
        self, inp: ShippingQuoteInput
    ) -> ToolResult[ShippingQuoteInfo]: ...

    async def get_order_items(self, inp: OrderItemsInput) -> ToolResult[OrderItems]: ...

    def policy_snapshot(self, day: date) -> PolicySnapshot:
        """The policy in force on ``day``, from the knowledge the tools read: the
        clause metadata the applicability check trusts (not a tool's output)."""
        ...

    async def model_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolResult[Any]:
        """A model-chosen read call: the name and arguments are untrusted."""
        ...


class WriteGateway(Protocol):
    """The write tools; only the turn runner calls them, at a commit point."""

    async def create_draft_order(
        self, inp: DraftOrderInput
    ) -> ToolResult[DraftResult]: ...

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]: ...

    async def handoff_to_staff(
        self, inp: HandoffInput
    ) -> ToolResult[HandoffResult]: ...


@dataclass(frozen=True, slots=True)
class RegistryTools:
    """The real gateway: the registered tools, with their authz, timeouts, traces."""

    ctx: ToolContext

    async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]:
        return await search_products(inp, self.ctx)

    def policy_snapshot(self, day: date) -> PolicySnapshot:
        if day == self.ctx.policy.as_of:
            return self.ctx.policy.snapshot
        return snapshot_at(self.ctx.knowledge, day)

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

    async def get_shipping_quote(
        self, inp: ShippingQuoteInput
    ) -> ToolResult[ShippingQuoteInfo]:
        return await get_shipping_quote(inp, self.ctx)

    async def get_order_items(self, inp: OrderItemsInput) -> ToolResult[OrderItems]:
        return await get_order_items(inp, self.ctx)

    async def model_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolResult[Any]:
        # The registry's own gate: unknown names and write tools are refused there.
        return await call_from_model(name, arguments, self.ctx)


@dataclass(frozen=True, slots=True)
class RegistryWrites:
    """The real write tools, with their commit-point checks and idempotency keys."""

    ctx: ToolContext

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        return await create_draft_order(inp, self.ctx)

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        return await create_return_request(inp, self.ctx)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        return await handoff_to_staff(inp, self.ctx)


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

    def policy_snapshot(self, day: date) -> PolicySnapshot:
        return self.tools.policy_snapshot(day)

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

    async def get_shipping_quote(
        self, inp: ShippingQuoteInput
    ) -> ToolResult[ShippingQuoteInfo]:
        result: ToolResult[ShippingQuoteInfo] = await self._once(
            "get_shipping_quote", inp, lambda: self.tools.get_shipping_quote(inp)
        )
        return result

    async def get_order_items(self, inp: OrderItemsInput) -> ToolResult[OrderItems]:
        result: ToolResult[OrderItems] = await self._once(
            "get_order_items", inp, lambda: self.tools.get_order_items(inp)
        )
        return result

    async def model_tool(
        self, name: str, arguments: Mapping[str, Any]
    ) -> ToolResult[Any]:
        return await self.tools.model_tool(name, arguments)


FlowNode = Callable[[Understanding, ToolGateway, Focus | None], Awaitable[FlowResult]]
# Write flows read and update the drafts in memory.
StatefulNode = Callable[[Understanding, ToolGateway, Memory], Awaitable[FlowResult]]
