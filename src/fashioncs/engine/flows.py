"""Flow nodes built so far, and the tool gateway they call through.

Each flow takes the validated ``Understanding`` and a ``ToolGateway`` and returns
typed segments; it never writes customer-facing text. Retrieval calls pass the
typed words as ``query`` and the accepted accent restoration as
``restored_query``, so lexical search keeps what the customer typed while the
dense side embeds the restored Vietnamese.

Built: ``product_info`` (search, product, price claim) and ``policy_faq`` (clause
claim). Every other flow is reported ``not_built`` by the controller.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Protocol

import structlog

from fashioncs.engine.render import Ask, AskKind, PolicyClaim, PriceClaim, Segment
from fashioncs.engine.routing import Flow
from fashioncs.engine.understanding import Understanding
from fashioncs.knowledge.normalize import tokens
from fashioncs.tools.base import Ok, ToolContext, ToolResult
from fashioncs.tools.ports import (
    Decision,
    PolicyQuery,
    PolicyResult,
    SearchInput,
    SearchResult,
    lookup_policy,
    search_products,
)
from fashioncs.tools.price import GetPriceInput, PriceInfo, get_price
from fashioncs.tools.product import (
    GetProductInput,
    ProductInfo,
    VariantInfo,
    get_product,
)

log = structlog.get_logger(__name__)

SEARCH_QUERY_MAX = 200
POLICY_QUERY_MAX = 300
MAX_CHOICES = 3
MAX_PRICED_VARIANTS = 6

FlowStatus = Literal["answered", "asked", "unavailable"]


@dataclass(frozen=True, slots=True)
class FlowResult:
    flow: Flow
    segments: tuple[Segment, ...]
    status: FlowStatus


class ToolGateway(Protocol):
    """The read tools the built flows use; one context per turn behind it."""

    async def search_products(self, inp: SearchInput) -> ToolResult[SearchResult]: ...

    async def lookup_policy(self, inp: PolicyQuery) -> ToolResult[PolicyResult]: ...

    async def get_product(self, inp: GetProductInput) -> ToolResult[ProductInfo]: ...

    async def get_price(self, inp: GetPriceInput) -> ToolResult[PriceInfo]: ...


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


def clip_words(text: str, restored: str | None, limit: int) -> tuple[str, str | None]:
    """The longest word prefix that fits ``limit`` on both forms.

    Cut at the same word on both, so the restoration still pairs word for word
    with the typed text (the port rejects anything else).
    """
    typed = text.split()
    paired = restored.split() if restored is not None else typed
    count = 0
    for n in range(1, len(typed) + 1):
        if max(len(" ".join(typed[:n])), len(" ".join(paired[:n]))) > limit:
            break
        count = n
    if count == 0:
        return text[:limit], None
    clipped = " ".join(typed[:count])
    return clipped, " ".join(paired[:count]) if restored is not None else None


def _asked(flow: Flow, ask: Ask) -> FlowResult:
    return FlowResult(flow, (ask,), "asked")


def _unavailable(flow: Flow, reason: str) -> FlowResult:
    log.warning("flow_unavailable", flow=flow.value, reason=reason)
    return FlowResult(flow, (), "unavailable")


def _clipped(u: Understanding, limit: int) -> tuple[str, str | None]:
    query, restored = clip_words(u.text, u.restored, limit)
    if query != u.text:
        # The tail is lost to retrieval; recorded so a miss can be traced to it.
        log.info("query_clipped", kept_chars=len(query), typed_chars=len(u.text))
    return query, restored


def _words(text: str) -> set[str]:
    return set(tokens(text))


def _refused(color: str, negations: tuple[str, ...]) -> bool:
    """Whether the customer said they do not want this color ("không lấy màu đen")."""
    words = _words(color)
    return bool(words) and any(words <= _words(n) for n in negations)


def _distinct(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _choose(product: ProductInfo, u: Understanding) -> list[VariantInfo] | Ask:
    """The variants the customer means, or the question that narrows them down.

    A named color that does not exist asks for the colors that do (never for a
    size the customer already gave); refused colors are never offered or priced.
    """
    size, color = u.entities.size, u.entities.color
    pool = [v for v in product.variants if not _refused(v.color, u.entities.negations)]
    if not pool:
        return Ask(AskKind.DESCRIBE_PRODUCT)
    if color is not None:
        colored = [v for v in pool if _words(color) <= _words(v.color)]
        if not colored:
            in_size = [v for v in pool if size is None or v.size == size] or pool
            return Ask(
                AskKind.WHICH_COLOR, options=_distinct([v.color for v in in_size])
            )
        pool = colored
    if size is not None:
        sized = [v for v in pool if v.size == size]
        if not sized:
            return Ask(AskKind.WHICH_SIZE, options=_distinct([v.size for v in pool]))
        pool = sized
    if len(pool) > MAX_PRICED_VARIANTS:
        if size is None:
            return Ask(AskKind.WHICH_SIZE, options=_distinct([v.size for v in pool]))
        return Ask(AskKind.WHICH_COLOR, options=_distinct([v.color for v in pool]))
    return pool


async def _prices(
    variants: list[VariantInfo], tools: ToolGateway
) -> list[tuple[VariantInfo, PriceInfo]] | str:
    """Each variant's price, or why the prices cannot be shown."""
    priced = []
    for variant in variants:
        price = await tools.get_price(GetPriceInput(sku=variant.sku))
        if not isinstance(price, Ok):
            return f"get_price:{price.code}"
        if not 0 < price.data.final_price <= price.data.list_price:
            # A price no claim can state truthfully: never shown, never guessed.
            return f"price_invalid:{variant.sku}"
        priced.append((variant, price.data))
    return priced


def _claims(
    product: ProductInfo,
    u: Understanding,
    priced: list[tuple[VariantInfo, PriceInfo]],
) -> tuple[PriceClaim, ...]:
    groups = {(p.list_price, p.final_price, p.promotions) for _, p in priced}
    shown = priced[:1] if len(groups) == 1 else priced[:MAX_CHOICES]
    by_color = len(shown) > 1 or u.entities.color is not None
    return tuple(
        PriceClaim(
            product=product.name,
            sku=variant.sku if len(priced) == 1 else None,
            size=u.entities.size,
            color=variant.color if by_color else None,
            list_price=price.list_price,
            final_price=price.final_price,
            promotions=tuple(p.label for p in price.promotions),
        )
        for variant, price in shown
    )


async def product_info(u: Understanding, tools: ToolGateway) -> FlowResult:
    flow = Flow.PRODUCT_INFO
    query, restored = _clipped(u, SEARCH_QUERY_MAX)
    found = await tools.search_products(
        SearchInput(query=query, restored_query=restored)
    )
    if not isinstance(found, Ok):
        return _unavailable(flow, f"search_products:{found.code}")
    candidates = found.data.candidates
    if found.data.decision is Decision.ABSTAIN or not candidates:
        return _asked(flow, Ask(AskKind.DESCRIBE_PRODUCT))
    if found.data.decision is Decision.CLARIFY and len(candidates) > 1:
        names = tuple(c.name for c in candidates[:MAX_CHOICES])
        return _asked(flow, Ask(AskKind.WHICH_PRODUCT, options=names))
    product = await tools.get_product(
        GetProductInput(style_code=candidates[0].style_code)
    )
    if not isinstance(product, Ok):
        return _unavailable(flow, f"get_product:{product.code}")
    chosen = _choose(product.data, u)
    if isinstance(chosen, Ask):
        return _asked(flow, chosen)
    priced = await _prices(chosen, tools)
    if isinstance(priced, str):
        return _unavailable(flow, priced)
    groups = {(p.list_price, p.final_price, p.promotions) for _, p in priced}
    if len(groups) > 1 and u.entities.size is None:
        sizes = _distinct([v.size for v, _ in priced])
        return _asked(flow, Ask(AskKind.WHICH_SIZE, options=sizes))
    return FlowResult(flow, _claims(product.data, u, priced), "answered")


async def policy_faq(u: Understanding, tools: ToolGateway) -> FlowResult:
    flow = Flow.POLICY_FAQ
    query, restored = _clipped(u, POLICY_QUERY_MAX)
    found = await tools.lookup_policy(PolicyQuery(query=query, restored_query=restored))
    if not isinstance(found, Ok):
        return _unavailable(flow, f"lookup_policy:{found.code}")
    clauses = found.data.clauses
    if found.data.decision is not Decision.ANSWER or not clauses:
        return _asked(flow, Ask(AskKind.POLICY_UNCLEAR))
    top = clauses[0]
    return FlowResult(
        flow,
        (PolicyClaim(clause_id=top.clause_id, title=top.title, text=top.text),),
        "answered",
    )


FlowNode = Callable[[Understanding, ToolGateway], Awaitable[FlowResult]]
BUILT: Mapping[Flow, FlowNode] = MappingProxyType(
    {Flow.PRODUCT_INFO: product_info, Flow.POLICY_FAQ: policy_faq}
)
