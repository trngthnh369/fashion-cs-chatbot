"""Segments of the write flows and the fallback, rendered by code.

Same rules as ``engine.render``: prices, totals and ids come from tool results or
from the quote the customer was shown, contact fields from the customer's own
words; a phone number is masked when echoed back. Nothing here promises an action
the system did not take: "đã gửi" only after the write tool returned an id.
"""

from __future__ import annotations

from dataclasses import dataclass

from fashioncs.domain.shipping import Method
from fashioncs.engine.register import Register
from fashioncs.engine.understanding import Language
from fashioncs.obs.logging import mask_phones
from fashioncs.tools.returns import ReturnReason


def vnd(amount: int, language: Language) -> str:
    grouped = f"{amount:,}"
    return grouped.replace(",", ".") + "đ" if language == "vi" else grouped + " VND"


@dataclass(frozen=True, slots=True)
class SummaryLine:
    product: str
    size: str
    color: str
    qty: int
    list_price: int
    final_price: int


@dataclass(frozen=True, slots=True)
class DraftSummary:
    lines: tuple[SummaryLine, ...]
    shipping_fee: int
    total: int
    name: str
    phone: str
    address: str
    method: Method


@dataclass(frozen=True, slots=True)
class DraftAck:
    draft_id: str


@dataclass(frozen=True, slots=True)
class VariantOut:
    product: str
    size: str
    color: str


@dataclass(frozen=True, slots=True)
class ReturnSummary:
    order_id: str
    item: str
    reason: ReturnReason
    used: bool
    tags_attached: bool


@dataclass(frozen=True, slots=True)
class ReturnAck:
    request_id: str


@dataclass(frozen=True, slots=True)
class ReturnIneligible:
    clause_id: str | None
    reason_code: str | None


@dataclass(frozen=True, slots=True)
class ReturnStaffReview:
    """A defect claim: staff decide from photos (owner decision M3)."""


@dataclass(frozen=True, slots=True)
class ReturnOwnerOnly:
    """The same text for an unknown order and someone else's order."""


@dataclass(frozen=True, slots=True)
class QuantityLimit:
    """More than one line takes; ``limit`` comes from the write tool's schema."""

    limit: int


@dataclass(frozen=True, slots=True)
class StaffWillHelp:
    """Only after ``handoff_to_staff`` returned a ticket."""


@dataclass(frozen=True, slots=True)
class ProductsFound:
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ComplaintHeard:
    """The complaint flow's apology; asks for the order id when none was given.

    Fixed text: no order fact, no compensation, no promise of an outcome.
    """

    ask_order_id: bool


@dataclass(frozen=True, slots=True)
class ComplaintHandedOff:
    """Only after ``handoff_to_staff`` returned a ticket for a complaint."""


@dataclass(frozen=True, slots=True)
class AbuseWarning:
    """The abuse guard's one warning (first strike); fixed text, no model call."""


@dataclass(frozen=True, slots=True)
class RateNotice:
    """The rate limit's one notice per window; staff get a ``rate_limited`` alert."""


@dataclass(frozen=True, slots=True)
class InjectionRedirect:
    """The injection guard's reply in ``block`` mode: a plain, polite redirect."""


@dataclass(frozen=True, slots=True)
class ShopWillReply:
    """The model is out of reach or a shared budget is spent (rows 13, 14).

    Staff are told through one alert per page and window; no fact is stated.
    """


@dataclass(frozen=True, slots=True)
class WriteReceived:
    """A confirmed write the LLM breaker holds: received, confirmed later.

    Never says the write is done: nothing was written yet (a Phase 6 job retries).
    """


@dataclass(frozen=True, slots=True)
class VipGreeting:
    """A VIP's greeting; the handoff's acknowledgement follows it."""


WriteSegment = (
    DraftSummary
    | DraftAck
    | VariantOut
    | ReturnSummary
    | ReturnAck
    | ReturnIneligible
    | ReturnStaffReview
    | ReturnOwnerOnly
    | QuantityLimit
    | StaffWillHelp
    | ProductsFound
    | ComplaintHeard
    | ComplaintHandedOff
    | AbuseWarning
    | RateNotice
    | InjectionRedirect
    | VipGreeting
    | ShopWillReply
    | WriteReceived
)

# The same classes as a tuple, for ``isinstance`` dispatch in ``engine.render``.
WRITE_TYPES = (
    DraftSummary,
    DraftAck,
    VariantOut,
    ReturnSummary,
    ReturnAck,
    ReturnIneligible,
    ReturnStaffReview,
    ReturnOwnerOnly,
    QuantityLimit,
    StaffWillHelp,
    ProductsFound,
    ComplaintHeard,
    ComplaintHandedOff,
    AbuseWarning,
    RateNotice,
    InjectionRedirect,
    VipGreeting,
    ShopWillReply,
    WriteReceived,
)

METHODS: dict[Language, dict[Method, str]] = {
    "vi": {
        Method.STANDARD: "giao tiêu chuẩn",
        Method.EXPRESS: "giao nhanh",
        Method.STORE_PICKUP: "nhận tại cửa hàng",
    },
    "en": {
        Method.STANDARD: "standard delivery",
        Method.EXPRESS: "express delivery",
        Method.STORE_PICKUP: "store pickup",
    },
}
REASONS: dict[Language, dict[ReturnReason, str]] = {
    "vi": {
        ReturnReason.DEFECT: "sản phẩm lỗi",
        ReturnReason.WRONG_ITEM: "giao nhầm sản phẩm",
        ReturnReason.SIZE_FIT: "không vừa size",
        ReturnReason.CHANGED_MIND: "đổi ý",
        ReturnReason.OTHER: "lý do khác",
    },
    "en": {
        ReturnReason.DEFECT: "a defect",
        ReturnReason.WRONG_ITEM: "a wrong item",
        ReturnReason.SIZE_FIT: "the size does not fit",
        ReturnReason.CHANGED_MIND: "a change of mind",
        ReturnReason.OTHER: "another reason",
    },
}
# Fixed reason codes the returns tool can give; anything else is the clause alone.
INELIGIBLE: dict[Language, dict[str, str]] = {
    "vi": {
        "order_cancelled": "đơn hàng đã hủy",
        "already_returned": "đơn hàng đã được trả",
        "already_requested": "sản phẩm này đã có yêu cầu đổi trả",
    },
    "en": {
        "order_cancelled": "the order was cancelled",
        "already_returned": "the order was already returned",
        "already_requested": "a return was already requested for this item",
    },
}


def _line(line: SummaryLine, language: Language) -> str:
    price = vnd(line.final_price, language)
    if language == "vi":
        text = (
            f"{line.qty} {line.product} size {line.size} màu {line.color} giá {price}"
        )
        if line.final_price < line.list_price:
            text += f" (giá gốc {vnd(line.list_price, language)})"
        return text
    text = f"{line.qty} x {line.product}, size {line.size}, {line.color}, {price} each"
    if line.final_price < line.list_price:
        text += f" (was {vnd(line.list_price, language)})"
    return text


def _summary(claim: DraftSummary, reg: Register, language: Language) -> str:
    lines = "; ".join(_line(x, language) for x in claim.lines)
    phone = mask_phones(claim.phone)
    method = METHODS[language][claim.method]
    if language == "vi":
        fee = (
            "miễn phí giao hàng"
            if claim.shipping_fee == 0
            else f"phí giao hàng {vnd(claim.shipping_fee, language)}"
        )
        return (
            f"đơn của {reg.addr_term} gồm {lines}, {method}, {fee}, tổng cộng "
            f"{vnd(claim.total, language)}; người nhận {claim.name}, {phone}, "
            f"{claim.address}"
        )
    fee = (
        "free delivery"
        if claim.shipping_fee == 0
        else f"delivery {vnd(claim.shipping_fee, language)}"
    )
    return (
        f"Your order: {lines}; {method}, {fee}, total {vnd(claim.total, language)}; "
        f"to {claim.name}, {phone}, {claim.address}"
    )


def _return_summary(claim: ReturnSummary, reg: Register, language: Language) -> str:
    reason = REASONS[language][claim.reason]
    if language == "vi":
        used = "đã mặc hoặc giặt" if claim.used else "chưa mặc, chưa giặt"
        tags = "còn tem mác" if claim.tags_attached else "không còn tem mác"
        return (
            f"yêu cầu đổi trả của {reg.addr_term}: {claim.item} trong đơn "
            f"{claim.order_id}, lý do {reason}, {used}, {tags}"
        )
    used = "worn or washed" if claim.used else "not worn or washed"
    tags = "tags attached" if claim.tags_attached else "tags removed"
    return (
        f"Your return: {claim.item} from order {claim.order_id}, because of "
        f"{reason}; {used}, {tags}"
    )


def _ineligible(claim: ReturnIneligible, language: Language) -> str:
    why = INELIGIBLE[language].get(claim.reason_code or "")
    clause = f" ({claim.clause_id})" if claim.clause_id else ""
    if language == "vi":
        base = "theo chính sách đổi trả" + clause
        detail = f", {why}" if why else ""
        return f"{base}, sản phẩm này không đủ điều kiện đổi trả{detail} ạ"
    detail = f": {why}" if why else ""
    return f"Under our returns policy{clause}, this item cannot be returned{detail}"


def write_sentence(segment: WriteSegment, reg: Register, language: Language) -> str:
    s, a = reg.self_term, reg.addr_term
    vi = language == "vi"
    if isinstance(segment, DraftSummary):
        return _summary(segment, reg, language)
    if isinstance(segment, DraftAck):
        if vi:
            return (
                f"{s} đã gửi đơn nháp {segment.draft_id} cho nhân viên, nhân viên sẽ "
                f"liên hệ xác nhận với {a} nha"
            )
        return (
            f"We have sent draft order {segment.draft_id} to our staff, who will "
            "contact you to confirm it"
        )
    if isinstance(segment, VariantOut):
        if vi:
            return (
                f"{segment.product} size {segment.size} màu {segment.color} hiện tạm "
                f"hết hàng online, {a} chọn size hoặc màu khác giúp {s} nha"
            )
        return (
            f"{segment.product} in size {segment.size}, {segment.color} is out of "
            "stock online; would you like another size or color?"
        )
    if isinstance(segment, ReturnSummary):
        return _return_summary(segment, reg, language)
    if isinstance(segment, ReturnAck):
        if vi:
            return (
                f"{s} đã ghi nhận yêu cầu {segment.request_id}, nhân viên sẽ liên hệ "
                f"{a} để hướng dẫn gửi hàng nha"
            )
        return (
            f"We have recorded request {segment.request_id}; our staff will contact "
            "you about sending the item back"
        )
    if isinstance(segment, ReturnIneligible):
        return _ineligible(segment, language)
    if isinstance(segment, ReturnStaffReview):
        if vi:
            return (
                f"với sản phẩm lỗi, {a} gửi giúp {s} ảnh sản phẩm nha, nhân viên sẽ "
                f"xem và hỗ trợ {a}"
            )
        return "For a defect, please send us photos; our staff will review them"
    if isinstance(segment, ReturnOwnerOnly):
        if vi:
            return (
                "yêu cầu đổi trả chỉ làm được từ tài khoản đã đặt đơn ạ, "
                f"{a} nhắn từ tài khoản đó giúp {s} nha"
            )
        return "Returns can only be requested from the account that placed the order"
    if isinstance(segment, QuantityLimit):
        if vi:
            return f"mỗi đơn {s} nhận tối đa {segment.limit} sản phẩm cho một mẫu ạ"
        return f"We take at most {segment.limit} of one item per order"
    if isinstance(segment, ComplaintHeard):
        if vi:
            sorry = f"{s} rất xin lỗi vì trải nghiệm chưa tốt của {a}"
            if segment.ask_order_id:
                return (
                    f"{sorry}, {a} gửi giúp {s} mã đơn hàng để nhân viên kiểm tra "
                    "nhanh hơn nha"
                )
            return sorry
        sorry = "We are very sorry about your experience"
        if segment.ask_order_id:
            return f"{sorry}; please send us your order number so staff can check it"
        return sorry
    if isinstance(segment, ComplaintHandedOff):
        if vi:
            return (
                f"{s} đã chuyển ngay cho nhân viên để ưu tiên xử lý, nhân viên sẽ "
                f"liên hệ {a} sớm nhất"
            )
        return "We have passed this to our staff as a priority; they will contact you"
    if isinstance(segment, AbuseWarning):
        if vi:
            return (
                f"{s} luôn sẵn lòng hỗ trợ {a}, mong {a} trao đổi lịch sự để {s} "
                f"giúp {a} tốt nhất nha"
            )
        return (
            "We are always happy to help; please keep the conversation respectful "
            "so we can assist you"
        )
    if isinstance(segment, RateNotice):
        if vi:
            return (
                f"{s} đã nhận các tin nhắn của {a}, {a} chờ {s} một chút để {s} xem "
                "và phản hồi nha"
            )
        return "We have your messages; please give us a moment to read them and reply"
    if isinstance(segment, InjectionRedirect):
        if vi:
            return (
                f"{s} hỗ trợ {a} về sản phẩm, đơn hàng và chính sách của shop ạ, "
                f"{a} cần {s} giúp gì nha"
            )
        return (
            "We can help with our products, orders and store policies; "
            "what do you need?"
        )
    if isinstance(segment, ShopWillReply):
        if vi:
            return f"{s} đã nhận tin nhắn của {a}, {s} sẽ phản hồi {a} sớm nhất nha"
        return "We have your message and will get back to you as soon as we can"
    if isinstance(segment, WriteReceived):
        if vi:
            return f"{s} đã nhận yêu cầu của {a}, {s} sẽ xác nhận lại với {a} sau nha"
        return "We have your request and will confirm it with you later"
    if isinstance(segment, VipGreeting):
        if vi:
            return f"{s} chào {a} ạ, {a} cứ nhắn yêu cầu của mình cho {s} nha"
        return "Hello and welcome back; please tell us what you need"
    if isinstance(segment, StaffWillHelp):
        if vi:
            return f"{s} đã chuyển cho nhân viên, nhân viên sẽ liên hệ hỗ trợ {a} nha"
        return "We have passed this to our staff, who will contact you"
    names = ", ".join(segment.names)
    if vi:
        return f"shop có {names} ạ, {a} muốn xem mẫu nào"
    return f"We have {names}; which one would you like to see?"
