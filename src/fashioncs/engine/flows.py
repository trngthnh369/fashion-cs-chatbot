"""Product and policy flows, and the registry of every built flow.

Each flow takes the validated ``Understanding``, a ``ToolGateway`` and the product
in focus, and returns typed segments; it never writes customer-facing text.
Retrieval calls pass the typed words as ``query`` and the accepted accent
restoration as ``restored_query``, so lexical search keeps what the customer typed
while the dense side embeds the restored Vietnamese.

Product resolution is shared by ``product_info``, ``stock_check`` and
``size_advice``: a message that names a product is searched; one that names none
("còn size M không?") is about the product in focus, which is re-read by code.

Built here: ``product_info`` (price), ``stock_check`` (stock by status),
``size_advice`` (size with its chart values), ``policy_faq`` (clause); in
``engine.service_flows``: ``order_status`` and ``smalltalk_offtopic``. Every other
flow is reported ``not_built`` by the controller.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import structlog

from fashioncs.domain.sizing import Confidence, SizeReason
from fashioncs.engine.applicability import (
    Subject,
    check_selection,
    picked,
    with_closure,
)
from fashioncs.engine.gateway import FlowNode, FlowResult, ToolGateway
from fashioncs.engine.memory import Focus
from fashioncs.engine.render import Ask, AskKind, PolicyClaim, PriceClaim
from fashioncs.engine.routing import Flow
from fashioncs.engine.service_claims import SizeClaim, StockClaim
from fashioncs.engine.service_flows import order_status, smalltalk_offtopic
from fashioncs.engine.understanding import Understanding
from fashioncs.knowledge.normalize import tokens
from fashioncs.knowledge.restore import align, default_teencode
from fashioncs.tools.base import Ok
from fashioncs.tools.ports import Decision, PolicyQuery, SearchInput
from fashioncs.tools.price import GetPriceInput, PriceInfo
from fashioncs.tools.product import GetProductInput, ProductInfo, VariantInfo
from fashioncs.tools.size import RecommendSizeInput
from fashioncs.tools.stock import CheckStockInput, StockStatus

log = structlog.get_logger(__name__)

SEARCH_QUERY_MAX = 200
POLICY_QUERY_MAX = 300
MAX_CHOICES = 3
MAX_PRICED_VARIANTS = 6


def clip_words(text: str, restored: str | None, limit: int) -> tuple[str, str | None]:
    """The longest word prefix that fits ``limit`` on both forms.

    Cut after the same typed word on both, so the normalized form still pairs
    with the typed text (the port rejects anything else); a teencode word and its
    expansion stay together.
    """
    typed = text.split()
    pairs = align(text, restored, default_teencode()) if restored is not None else None
    paired = [t for _, t in pairs] if pairs is not None else typed
    count = 0
    for n in range(1, len(typed) + 1):
        if max(len(" ".join(typed[:n])), len(" ".join(paired[:n]))) > limit:
            break
        count = n
    if count == 0:
        return text[:limit], None
    clipped = " ".join(typed[:count])
    return clipped, " ".join(paired[:count]) if pairs is not None else None


def _asked(
    flow: Flow, ask: Ask, focus: Focus | None = None, *, drop_focus: bool = False
) -> FlowResult:
    return FlowResult(flow, (ask,), "asked", focus, drop_focus)


def _unavailable(flow: Flow, reason: str) -> FlowResult:
    log.warning("flow_unavailable", flow=flow.value, reason=reason)
    return FlowResult(flow, (), "unavailable")


def _clipped(u: Understanding, limit: int) -> tuple[str, str | None]:
    query, restored = clip_words(u.text, u.restored, limit)
    if query != u.text:
        # The tail is lost to retrieval; recorded so a miss can be traced to it.
        log.info("query_clipped", kept_chars=len(query), typed_chars=len(u.text))
    return query, restored


# --- shared product resolution -----------------------------------------------------


async def _product(
    flow: Flow, u: Understanding, tools: ToolGateway, focus: Focus | None
) -> ProductInfo | FlowResult:
    """The product the customer means, or the flow's answer when there is none."""
    if focus is not None and not u.names_product:
        style_code = focus.style_code
    else:
        query, restored = _clipped(u, SEARCH_QUERY_MAX)
        found = await tools.search_products(
            SearchInput(query=query, restored_query=restored)
        )
        if not isinstance(found, Ok):
            return _unavailable(flow, f"search_products:{found.code}")
        candidates = found.data.candidates
        # The customer named something else: the old focus no longer holds.
        if found.data.decision is Decision.ABSTAIN or not candidates:
            return _asked(flow, Ask(AskKind.DESCRIBE_PRODUCT), drop_focus=True)
        if found.data.decision is Decision.CLARIFY and len(candidates) > 1:
            names = tuple(c.name for c in candidates[:MAX_CHOICES])
            ask = Ask(AskKind.WHICH_PRODUCT, options=names)
            return _asked(flow, ask, drop_focus=True)
        style_code = candidates[0].style_code
    product = await tools.get_product(GetProductInput(style_code=style_code))
    if not isinstance(product, Ok):
        return _unavailable(flow, f"get_product:{product.code}")
    if not product.data.variants:
        return _unavailable(flow, f"no_variants:{product.data.style_code}")
    return product.data


def _focus(product: ProductInfo) -> Focus:
    return Focus(style_code=product.style_code, name=product.name)


def _words(text: str) -> set[str]:
    return set(tokens(text))


def _refused(color: str, negations: tuple[str, ...]) -> bool:
    """Whether the customer said they do not want this color ("không lấy màu đen")."""
    words = _words(color)
    return bool(words) and any(words <= _words(n) for n in negations)


def _distinct(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _choose(
    product: ProductInfo, u: Understanding, cap: int = MAX_PRICED_VARIANTS
) -> list[VariantInfo] | Ask:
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
    if len(pool) > cap:
        if size is None:
            return Ask(AskKind.WHICH_SIZE, options=_distinct([v.size for v in pool]))
        return Ask(AskKind.WHICH_COLOR, options=_distinct([v.color for v in pool]))
    return pool


# --- product_info: the price ----------------------------------------------------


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


async def product_info(
    u: Understanding, tools: ToolGateway, focus: Focus | None
) -> FlowResult:
    flow = Flow.PRODUCT_INFO
    product = await _product(flow, u, tools, focus)
    if isinstance(product, FlowResult):
        return product
    chosen = _choose(product, u)
    if isinstance(chosen, Ask):
        return _asked(flow, chosen, _focus(product))
    priced = await _prices(chosen, tools)
    if isinstance(priced, str):
        return _unavailable(flow, priced)
    groups = {(p.list_price, p.final_price, p.promotions) for _, p in priced}
    if len(groups) > 1 and u.entities.size is None:
        sizes = _distinct([v.size for v, _ in priced])
        return _asked(flow, Ask(AskKind.WHICH_SIZE, options=sizes), _focus(product))
    return FlowResult(flow, _claims(product, u, priced), "answered", _focus(product))


# --- stock_check: status only, never a quantity ----------------------------------


async def stock_check(
    u: Understanding, tools: ToolGateway, focus: Focus | None
) -> FlowResult:
    flow = Flow.STOCK_CHECK
    product = await _product(flow, u, tools, focus)
    if isinstance(product, FlowResult):
        return product
    sizes = _distinct([v.size for v in product.variants])
    chosen = _choose(product, u, cap=MAX_CHOICES)
    if isinstance(chosen, Ask):
        return _asked(flow, chosen, _focus(product))
    offered = _distinct([v.size for v in chosen])
    if u.entities.size is None and len(offered) > 1:
        # Stock is per variant: without a size there is nothing true to say yet.
        # The options are the sizes of the color asked for, never a refused one.
        ask = Ask(AskKind.WHICH_SIZE, options=offered)
        return _asked(flow, ask, _focus(product))
    claims = []
    for variant in chosen:
        stock = await tools.check_stock(CheckStockInput(sku=variant.sku))
        if not isinstance(stock, Ok):
            return _unavailable(flow, f"check_stock:{stock.code}")
        claims.append(
            StockClaim(
                product=product.name,
                size=variant.size if len(sizes) > 1 else None,
                color=(
                    variant.color
                    if len(chosen) > 1 or u.entities.color is not None
                    else None
                ),
                online=stock.data.online_status,
                stores=tuple(
                    s.name
                    for s in stock.data.by_location
                    if s.status is not StockStatus.OUT
                ),
            )
        )
    return FlowResult(flow, tuple(claims), "answered", _focus(product))


# --- size_advice: the size tool's recommendation with its chart values -------------


async def size_advice(
    u: Understanding, tools: ToolGateway, focus: Focus | None
) -> FlowResult:
    flow = Flow.SIZE_ADVICE
    product = await _product(flow, u, tools, focus)
    if isinstance(product, FlowResult):
        return product
    e = u.entities
    advice = await tools.recommend_size(
        RecommendSizeInput(
            style_code=product.style_code,
            height_cm=e.height_cm,
            weight_kg=e.weight_kg,
            fit_pref=e.fit_pref,
            usual_size=e.usual_size,
        )
    )
    if not isinstance(advice, Ok):
        return _unavailable(flow, f"recommend_size:{advice.code}")
    result = advice.data
    if result.status == "needs_more_info" or result.size is None:
        ask = Ask(AskKind.BODY_MEASURES, options=result.needs_more_info)
        return _asked(flow, ask, _focus(product))
    chart = result.measurements.get(result.size)
    values = (
        tuple(
            (name, cm)
            for name in ("chest", "waist", "hip", "length")
            if (cm := getattr(chart, name)) is not None
        )
        if chart is not None
        else ()
    )
    claim = SizeClaim(
        product=product.name,
        size=result.size,
        alternatives=result.alternatives,
        measurements=values,
        height_cm=e.height_cm,
        weight_kg=e.weight_kg,
        confidence=Confidence(result.confidence or Confidence.LOW.value),
        reason=SizeReason(result.reason or SizeReason.OUTSIDE_CHART.value),
    )
    return FlowResult(flow, (claim,), "answered", _focus(product))


# --- policy_faq --------------------------------------------------------------------


async def policy_faq(
    u: Understanding, tools: ToolGateway, focus: Focus | None
) -> FlowResult:
    flow = Flow.POLICY_FAQ
    query, restored = _clipped(u, POLICY_QUERY_MAX)
    found = await tools.lookup_policy(PolicyQuery(query=query, restored_query=restored))
    if not isinstance(found, Ok):
        return _unavailable(flow, f"lookup_policy:{found.code}")
    clauses = found.data.clauses
    if found.data.decision is not Decision.ANSWER or not clauses:
        return _asked(flow, Ask(AskKind.POLICY_UNCLEAR))
    # The rule with its exceptions (``depends_on``), checked before it is shown:
    # a general question's subject is the lookup's day (no order in scope).
    shown = with_closure(clauses[0], clauses)
    day = found.data.as_of
    check = check_selection(picked(shown), Subject(day), tools.policy_snapshot(day))
    if check.action != "render":
        log.info("policy_not_applicable", flow=flow.value, failures=len(check.reasons))
        return _asked(flow, Ask(AskKind.POLICY_UNCLEAR))
    return FlowResult(
        flow,
        tuple(PolicyClaim(c.clause_id, c.title, c.text) for c in shown),
        "answered",
    )


BUILT: Mapping[Flow, FlowNode] = MappingProxyType(
    {
        Flow.PRODUCT_INFO: product_info,
        Flow.STOCK_CHECK: stock_check,
        Flow.SIZE_ADVICE: size_advice,
        Flow.POLICY_FAQ: policy_faq,
        Flow.ORDER_STATUS: order_status,
        Flow.SMALLTALK_OFFTOPIC: smalltalk_offtopic,
    }
)
