"""The write flows: ``order_capture`` and ``return_exchange``.

Both build a draft over several turns from tool reads and the customer's own
words, show a code-rendered confirm, and on an explicit "yes" to the version shown
return a ``CommitRequest``. They never write: the turn runner does, at an explicit
commit point (``engine.commit``), and renders the outcome.

Rules shared by both:

- a "yes" counts only while this flow's confirm is the pending ask, for the
  version that was shown, and when the message is little more than the agreement
  (``Understanding.affirmation``); anything else re-opens or re-shows the draft;
- any change to the content bumps the version and clears what was shown;
- one item per draft (a second item is a later slice).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Annotated

from pydantic import TypeAdapter, ValidationError

from fashioncs.domain.shipping import Method
from fashioncs.engine.complaint import complaint
from fashioncs.engine.drafts import (
    CommitRequest,
    DraftLine,
    OrderDraft,
    Quote,
    ReturnDraft,
)
from fashioncs.engine.flows import _choose, _product, _refused, _unavailable
from fashioncs.engine.gateway import FlowResult, StatefulNode, ToolGateway
from fashioncs.engine.memory import Focus, Memory
from fashioncs.engine.render import Ask, AskKind, Segment
from fashioncs.engine.routing import Flow
from fashioncs.engine.understanding import Understanding
from fashioncs.engine.write_claims import (
    DraftSummary,
    QuantityLimit,
    ReturnOwnerOnly,
    ReturnSummary,
    SummaryLine,
    VariantOut,
)
from fashioncs.knowledge.normalize import tokens
from fashioncs.tools.base import Err, ErrorCode, Ok
from fashioncs.tools.draft_order import MAX_LINE_QTY, DraftCustomer
from fashioncs.tools.order_items import OrderItem, OrderItemsInput
from fashioncs.tools.price import GetPriceInput
from fashioncs.tools.product import ProductInfo
from fashioncs.tools.returns import ReturnReason
from fashioncs.tools.shipping import ShippingQuoteInput
from fashioncs.tools.stock import CheckStockInput, StockStatus

ADDRESS_PARTS = 3  # street, ward or district, city
MAX_ITEM_CHOICES = 5
EXPRESS_WORDS = ("giao nhanh", "hỏa tốc", "hoả tốc", "express")
STANDARD_WORDS = ("giao thường", "giao tiêu chuẩn", "tiêu chuẩn", "standard")


def _pending(memory: Memory, flow: Flow) -> str | None:
    p = memory.pending
    return p.ask if p is not None and flow.value in p.flows else None


def _asked(flow: Flow, ask: Ask, **draft: object) -> FlowResult:
    return FlowResult(flow, (ask,), "asked", **draft)  # type: ignore[arg-type]


def _lower(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


# --- order_capture ---------------------------------------------------------------


def _address(raw: str) -> tuple[str, str, str] | None:
    """``(street, ward, city)`` from "12 Lê Lợi, Bến Nghé, Hồ Chí Minh"."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) < ADDRESS_PARTS:
        return None
    return ", ".join(parts[:-2]), parts[-2], parts[-1]


def _fits(field: str, value: str) -> bool:
    """The write tool's own limit for a contact field (its schema is the source)."""
    try:
        TypeAdapter(Annotated[str, DraftCustomer.model_fields[field]]).validate_python(
            value
        )
    except ValidationError:
        return False
    return True


def _with_contact(draft: OrderDraft, u: Understanding) -> OrderDraft | Ask:
    e = u.entities
    fields: dict[str, object] = {}
    if e.name is not None:
        if not _fits("name", e.name):
            return Ask(AskKind.ORDER_DETAILS, options=("name",))
        fields["name"] = e.name
    if e.phone is not None:
        fields["phone"] = e.phone
    if e.address is not None:
        parsed = _address(e.address)
        if parsed is None or not all(
            _fits(f, v) for f, v in zip(("street", "ward", "city"), parsed, strict=True)
        ):
            return Ask(AskKind.ORDER_ADDRESS)
        fields["street"], fields["ward"], fields["city"] = parsed
    lowered = _lower(u.text)
    if any(_has(lowered, w) for w in EXPRESS_WORDS):
        fields["method"] = Method.EXPRESS
    elif any(_has(lowered, w) for w in STANDARD_WORDS):
        fields["method"] = Method.STANDARD
    return draft.changed(**fields) if fields else draft


def _missing(draft: OrderDraft) -> tuple[str, ...]:
    missing = []
    if draft.name is None:
        missing.append("name")
    if draft.phone is None:
        missing.append("phone")
    if draft.city is None:
        missing.append("address")
    return tuple(missing[:2])  # one or two at a time


async def _line(
    u: Understanding, tools: ToolGateway, product: ProductInfo, draft: OrderDraft
) -> DraftLine | Ask | FlowResult:
    """The variant the customer wants, priced and in stock online."""
    flow = Flow.ORDER_CAPTURE
    chosen = _choose(product, _keeping(u, draft, product), cap=1)
    if isinstance(chosen, Ask):
        return chosen
    variant = chosen[0]
    price = await tools.get_price(GetPriceInput(sku=variant.sku))
    if not isinstance(price, Ok):
        return _unavailable(flow, f"get_price:{price.code}")
    if not 0 < price.data.final_price <= price.data.list_price:
        return _unavailable(flow, f"price_invalid:{variant.sku}")
    stock = await tools.check_stock(CheckStockInput(sku=variant.sku))
    if not isinstance(stock, Ok):
        return _unavailable(flow, f"check_stock:{stock.code}")
    if stock.data.online_status is StockStatus.OUT:
        out = VariantOut(product.name, variant.size, variant.color)
        return FlowResult(
            flow,
            (out, Ask(AskKind.ORDER_CHANGE)),
            "asked",
            Focus(product.style_code, product.name),
            order=draft,
        )
    previous = draft.lines[0].qty if draft.lines else 1
    qty = u.entities.quantity or previous
    if qty > MAX_LINE_QTY:
        return _too_many(product, draft)
    return DraftLine(
        sku=variant.sku,
        style_code=product.style_code,
        product=product.name,
        size=variant.size,
        color=variant.color,
        qty=qty,
        list_price=price.data.list_price,
        final_price=price.data.final_price,
    )


def _keeping(
    u: Understanding, draft: OrderDraft, product: ProductInfo
) -> Understanding:
    """A change that names one attribute keeps the draft line's other one.

    "đổi size L" on a white M stays white; "đổi màu trắng" on a black L stays L.
    Only for the same product, and never a color the customer just refused.
    """
    line = draft.lines[0] if draft.lines else None
    if line is None or line.style_code != product.style_code:
        return u
    e = u.entities
    size = e.size if e.size is not None else line.size
    color = e.color
    if color is None and not _refused(line.color, e.negations):
        color = line.color
    return replace(u, entities=replace(e, size=size, color=color))


def _too_many(product: ProductInfo, draft: OrderDraft) -> FlowResult:
    """More than the write tool takes on one line: say the limit, ask again."""
    return FlowResult(
        Flow.ORDER_CAPTURE,
        (QuantityLimit(MAX_LINE_QTY), Ask(AskKind.ORDER_CHANGE)),
        "asked",
        Focus(product.style_code, product.name),
        order=draft,
    )


def _draft_focus(draft: OrderDraft) -> Focus | None:
    line = draft.lines[0] if draft.lines else None
    return Focus(line.style_code, line.product) if line is not None else None


def _names_variant(u: Understanding) -> bool:
    e = u.entities
    return u.names_product or e.size is not None or e.color is not None


async def _with_line(
    u: Understanding, tools: ToolGateway, memory: Memory, draft: OrderDraft
) -> OrderDraft | FlowResult:
    flow = Flow.ORDER_CAPTURE
    if draft.lines and not _names_variant(u):
        if u.entities.quantity is not None:
            if u.entities.quantity > MAX_LINE_QTY:
                return FlowResult(
                    flow,
                    (QuantityLimit(MAX_LINE_QTY), Ask(AskKind.ORDER_CHANGE)),
                    "asked",
                    order=draft,
                )
            line = draft.lines[0].model_copy(update={"qty": u.entities.quantity})
            return draft.changed(lines=(line,))
        return draft
    # A variant change on an existing draft stays on the draft's own product;
    # only a message that names a product searches.
    focus = _draft_focus(draft) or memory.focus
    product = await _product(flow, u, tools, focus)
    if isinstance(product, FlowResult):
        return FlowResult(
            product.flow,
            product.segments,
            product.status,
            product.focus,
            product.drop_focus,
            order=draft,
        )
    picked = await _line(u, tools, product, draft)
    focus = Focus(product.style_code, product.name)
    if isinstance(picked, Ask):
        return FlowResult(flow, (picked,), "asked", focus, order=draft)
    if isinstance(picked, FlowResult):
        return picked
    return draft.changed(lines=(picked,))


async def _quoted(
    draft: OrderDraft, tools: ToolGateway
) -> OrderDraft | Ask | FlowResult:
    flow = Flow.ORDER_CAPTURE
    # Re-priced at every quote: the confirm shows today's price, not the one read
    # when the item was first picked.
    line = draft.lines[0]
    price = await tools.get_price(GetPriceInput(sku=line.sku))
    if not isinstance(price, Ok):
        return _unavailable(flow, f"get_price:{price.code}")
    if not 0 < price.data.final_price <= price.data.list_price:
        return _unavailable(flow, f"price_invalid:{line.sku}")
    line = line.model_copy(
        update={
            "list_price": price.data.list_price,
            "final_price": price.data.final_price,
        }
    )
    draft = draft.model_copy(update={"lines": (line,)})
    subtotal = line.final_price * line.qty
    shipping = await tools.get_shipping_quote(
        ShippingQuoteInput(
            city=draft.city or "",
            ward=draft.ward,
            method=draft.method,
            subtotal=subtotal,
        )
    )
    if isinstance(shipping, Err):
        if shipping.code is ErrorCode.INVALID_INPUT:
            # Unknown cities fall back to the nationwide rule, so this is a method
            # not offered there (express); standard always has a rule.
            if draft.method is Method.EXPRESS:
                return Ask(AskKind.ORDER_CHANGE)
            return Ask(AskKind.ORDER_ADDRESS)
        return _unavailable(flow, f"get_shipping_quote:{shipping.code}")
    quote = Quote(
        version=draft.version,
        shipping_fee=shipping.data.fee,
        total=subtotal + shipping.data.fee,
        free_shipping=shipping.data.free_shipping_applied,
    )
    return draft.model_copy(update={"quote": quote})


def _summary(draft: OrderDraft) -> DraftSummary:
    if draft.quote is None or draft.name is None or draft.phone is None:
        raise ValueError("a draft summary needs a quote, a name and a phone")
    return DraftSummary(
        lines=tuple(
            SummaryLine(x.product, x.size, x.color, x.qty, x.list_price, x.final_price)
            for x in draft.lines
        ),
        shipping_fee=draft.quote.shipping_fee,
        total=draft.quote.total,
        name=draft.name,
        phone=draft.phone,
        address=", ".join(p for p in (draft.street, draft.ward, draft.city) if p),
        method=draft.method,
    )


def draft_payload(draft: OrderDraft) -> dict[str, object]:
    """``create_draft_order`` input from the quote shown; the runner adds the key."""
    if draft.quote is None:
        raise ValueError("only a quoted draft can be committed")
    return {
        "version": draft.version,
        "lines": [
            {"sku": x.sku, "qty": x.qty, "confirmed_unit_price": x.final_price}
            for x in draft.lines
        ],
        "customer": {
            "name": draft.name,
            "phone": draft.phone,
            "street": draft.street,
            "ward": draft.ward,
            "city": draft.city,
        },
        "method": draft.method.value,
        "pickup_store": draft.pickup_store,
        "confirmed_shipping_fee": draft.quote.shipping_fee,
        "confirmed_total": draft.quote.total,
    }


async def order_capture(
    u: Understanding, tools: ToolGateway, memory: Memory
) -> FlowResult:
    flow = Flow.ORDER_CAPTURE
    draft = memory.order or OrderDraft()
    pending = _pending(memory, flow)
    confirming = pending in (AskKind.CONFIRM_ORDER, AskKind.RECONFIRM)
    shown = (
        confirming and draft.quote is not None and draft.quote.version == draft.version
    )
    if shown and u.affirmation == "yes":
        commit = CommitRequest(
            kind="draft_order",
            payload=dict(draft_payload(draft)),
            version=draft.version,
        )
        return FlowResult(flow, (), "committing", order=draft, commit=commit)
    lined = await _with_line(u, tools, memory, draft)
    if isinstance(lined, FlowResult):
        return lined
    contact = _with_contact(lined, u)
    if isinstance(contact, Ask):
        return _asked(flow, contact, order=lined)
    if shown and u.affirmation == "no" and contact == draft:
        # "chưa" alone: ask what to change; "thôi giao thường" carries the change.
        return _asked(flow, Ask(AskKind.ORDER_CHANGE), order=draft)
    focus = _draft_focus(contact)
    if missing := _missing(contact):
        details = Ask(AskKind.ORDER_DETAILS, options=missing)
        return FlowResult(flow, (details,), "asked", focus, order=contact)
    quoted = await _quoted(contact, tools)
    if isinstance(quoted, (Ask, FlowResult)):
        return (
            quoted
            if isinstance(quoted, FlowResult)
            else _asked(flow, quoted, order=contact)
        )
    ask = AskKind.RECONFIRM if quoted.aborts else AskKind.CONFIRM_ORDER
    return FlowResult(flow, (_summary(quoted), Ask(ask)), "asked", focus, order=quoted)


# --- return_exchange ---------------------------------------------------------------

# Matched on the lowercased accented text, most specific first; the customer
# sees the reason in the confirm and can correct it.
REASON_PHRASES: tuple[tuple[ReturnReason, tuple[str, ...]], ...] = (
    (
        ReturnReason.WRONG_ITEM,
        ("giao nhầm", "sai mẫu", "sai màu", "nhầm", "wrong item"),
    ),
    (
        ReturnReason.DEFECT,
        ("lỗi", "hư", "hỏng", "rách", "bung chỉ", "phai màu", "defect", "broken"),
    ),  # "xin lỗi" (sorry) is excluded in ``_has``
    (
        ReturnReason.SIZE_FIT,
        ("không vừa", "ko vừa", "chật", "rộng quá", "nhỏ quá", "size", "too small"),
    ),
    (
        ReturnReason.CHANGED_MIND,
        ("đổi ý", "không thích", "ko thích", "không ưng", "changed my mind"),
    ),
)
# Negative phrases first: "không còn tem" contains "còn tem".
USED_PHRASES = (
    (
        False,
        ("chưa mặc", "chưa giặt", "chưa sử dụng", "chưa dùng", "còn mới", "unworn"),
    ),
    (True, ("đã mặc", "mặc rồi", "đã giặt", "giặt rồi", "đã dùng", "worn", "washed")),
)
TAG_PHRASES = (
    (
        False,
        ("không còn tem", "ko còn tem", "mất tem", "cắt tem", "cắt mác", "bỏ tem"),
    ),
    (True, ("còn tem", "còn mác", "nguyên tem", "tags attached", "tags on")),
)


def _has(lowered: str, phrase: str) -> bool:
    """``phrase`` as whole words: "hư" (broken) is not inside "chưa" (not yet)."""
    pattern = rf"(?<!xin )(?<!\w){re.escape(phrase)}(?!\w)"
    return re.search(pattern, lowered) is not None


def _phrase[T](text: str, table: tuple[tuple[T, tuple[str, ...]], ...]) -> T | None:
    lowered = _lower(text)
    for value, phrases in table:
        if any(_has(lowered, p) for p in phrases):
            return value
    return None


def _label(item: OrderItem) -> str:
    return f"{item.product} size {item.size} màu {item.color}"


def _pick(items: tuple[OrderItem, ...], u: Understanding) -> OrderItem | None:
    if len(items) == 1:
        return items[0]
    words = set(tokens(u.text))
    e = u.entities
    fits = [
        i
        for i in items
        if (e.size is None or i.size == e.size)
        and (e.color is None or set(tokens(e.color)) <= set(tokens(i.color)))
        and (e.size or e.color or set(tokens(i.product)) & words)
    ]
    return fits[0] if len(fits) == 1 else None


def return_payload(draft: ReturnDraft) -> dict[str, object]:
    if draft.sku is None or draft.reason is None or draft.used is None:
        raise ValueError("only a complete return can be committed")
    return {
        "order_id": draft.order_id,
        "items": [
            {
                "sku": draft.sku,
                "qty": draft.qty,
                "used": draft.used,
                "tags_attached": bool(draft.tags_attached),
            }
        ],
        "reason": draft.reason.value,
    }


async def _items(
    tools: ToolGateway, order_id: str
) -> tuple[OrderItem, ...] | FlowResult:
    flow = Flow.RETURN_EXCHANGE
    found = await tools.get_order_items(OrderItemsInput(order_id=order_id))
    if isinstance(found, Ok):
        return found.data.items
    if found.code is ErrorCode.FORBIDDEN:
        # One reply for an unknown order and someone else's: nothing is revealed.
        return FlowResult(flow, (ReturnOwnerOnly(),), "answered", clear_ret=True)
    if found.code is ErrorCode.INVALID_INPUT:
        return _asked(flow, Ask(AskKind.ORDER_ID), clear_ret=True)
    return _unavailable(flow, f"get_order_items:{found.code}")


def _with_answers(draft: ReturnDraft, u: Understanding) -> ReturnDraft:
    fields: dict[str, object] = {}
    if (reason := _phrase(u.text, REASON_PHRASES)) is not None:
        fields["reason"] = reason
    if (used := _phrase(u.text, USED_PHRASES)) is not None:
        fields["used"] = used
    if (tags := _phrase(u.text, TAG_PHRASES)) is not None:
        fields["tags_attached"] = tags
    return draft.changed(**fields) if fields else draft


async def return_exchange(
    u: Understanding, tools: ToolGateway, memory: Memory
) -> FlowResult:
    flow = Flow.RETURN_EXCHANGE
    order_id = u.entities.order_id
    draft = memory.ret
    if draft is None or (order_id is not None and order_id != draft.order_id):
        if order_id is None:
            return _asked(flow, Ask(AskKind.ORDER_ID))
        draft = ReturnDraft(order_id=order_id)
    pending = _pending(memory, flow)
    shown = pending == AskKind.CONFIRM_RETURN and draft.shown == draft.version
    if shown and u.affirmation == "yes":
        commit = CommitRequest(
            kind="return_request",
            payload=dict(return_payload(draft)),
            version=draft.version,
        )
        return FlowResult(flow, (), "committing", ret=draft, commit=commit)
    items = await _items(tools, draft.order_id)
    if isinstance(items, FlowResult):
        return items
    picked = _with_item(draft, items, u)
    if isinstance(picked, FlowResult):
        return picked
    answered = _with_answers(picked, u)
    if shown and u.affirmation == "no" and answered == draft:
        return _asked(flow, Ask(AskKind.ORDER_CHANGE), ret=draft)
    return _return_confirm(answered)


def _with_item(
    draft: ReturnDraft, items: tuple[OrderItem, ...], u: Understanding
) -> ReturnDraft | FlowResult:
    flow = Flow.RETURN_EXCHANGE
    if draft.sku is not None and not _names_variant(u):
        return draft
    item = _pick(items, u)
    if item is not None:
        return draft.changed(sku=item.sku, item_label=_label(item))
    options = tuple(_label(i) for i in items[:MAX_ITEM_CHOICES])
    if not options:
        return _unavailable(flow, f"no_items:{draft.order_id}")
    return _asked(flow, Ask(AskKind.RETURN_ITEM, options=options), ret=draft)


def _return_confirm(draft: ReturnDraft) -> FlowResult:
    """Ask what is missing, then show the request with only what the customer said."""
    flow = Flow.RETURN_EXCHANGE
    reason = draft.reason
    if reason is None:
        return _asked(flow, Ask(AskKind.RETURN_REASON), ret=draft)
    # Asked for a defect claim too: staff receive only conditions the customer gave.
    missing = tuple(f for f in ("used", "tags_attached") if getattr(draft, f) is None)
    if missing:
        return _asked(flow, Ask(AskKind.RETURN_CONDITION, options=missing), ret=draft)
    shown = draft.model_copy(update={"shown": draft.version})
    summary: Segment = ReturnSummary(
        order_id=draft.order_id,
        item=draft.item_label or "",
        reason=reason,
        used=bool(draft.used),
        tags_attached=bool(draft.tags_attached),
    )
    return FlowResult(flow, (summary, Ask(AskKind.CONFIRM_RETURN)), "asked", ret=shown)


STATEFUL: Mapping[Flow, StatefulNode] = MappingProxyType(
    {
        Flow.ORDER_CAPTURE: order_capture,
        Flow.RETURN_EXCHANGE: return_exchange,
        Flow.COMPLAINT: complaint,
    }
)
