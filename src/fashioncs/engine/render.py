"""Reply segments and their code-owned rendering.

Every fact a customer reads comes from a typed segment rendered here from tool
results; no model text reaches this module. This slice covers the segments the
controller produces so far: price and policy claims and the asks here, stock, size,
order-status and phrase-bank segments in ``engine.service_claims``.

Price rule (coordinator decision, 2026-11-21): when the price the customer pays is
below the list price, the reply shows both, so a customer who filtered on the sale
price is never surprised by a higher number elsewhere. A member-tier discount
counts the same as a promotion here: the claim renders whatever ``get_price``
returned for this caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fashioncs.domain.sizing import MIN_SIGNALS, SIGNAL_FIELDS
from fashioncs.engine.register import Register
from fashioncs.engine.service_claims import ServiceSegment, service_sentence
from fashioncs.engine.understanding import Intent, Language
from fashioncs.engine.write_claims import (
    WRITE_TYPES,
    WriteSegment,
    write_sentence,
)


class AskKind(StrEnum):
    REPHRASE = "rephrase"
    WHICH_PRODUCT = "which_product"
    WHICH_SIZE = "which_size"
    WHICH_COLOR = "which_color"
    DESCRIBE_PRODUCT = "describe_product"
    POLICY_UNCLEAR = "policy_unclear"
    MORE_TOPICS = "more_topics"
    ORDER_ID = "order_id"
    PHONE_LAST4 = "phone_last4"
    ORDER_NOT_VERIFIED = "order_not_verified"
    BODY_MEASURES = "body_measures"
    ORDER_DETAILS = "order_details"
    ORDER_ADDRESS = "order_address"
    CONFIRM_ORDER = "confirm_order"
    ORDER_CHANGE = "order_change"
    RECONFIRM = "reconfirm"
    RETURN_ITEM = "return_item"
    RETURN_REASON = "return_reason"
    RETURN_CONDITION = "return_condition"
    CONFIRM_RETURN = "confirm_return"


CHOICE_KINDS = frozenset(
    {
        AskKind.WHICH_PRODUCT,
        AskKind.WHICH_SIZE,
        AskKind.WHICH_COLOR,
        AskKind.RETURN_ITEM,
    }
)
# Asks whose options name fields, each from its own closed table.
FIELD_KINDS = frozenset({AskKind.ORDER_DETAILS, AskKind.RETURN_CONDITION})
ORDER_FIELDS: dict[Language, dict[str, str]] = {
    "vi": {
        "name": "tên người nhận",
        "phone": "số điện thoại",
        "address": (
            "địa chỉ giao hàng (số nhà và đường, phường hoặc quận, tỉnh hoặc thành phố)"
        ),
    },
    "en": {
        "name": "the recipient's name",
        "phone": "a phone number",
        "address": "the delivery address (street, ward or district, city)",
    },
}
CONDITION_FIELDS: dict[Language, dict[str, str]] = {
    "vi": {
        "used": "sản phẩm đã mặc hoặc giặt chưa",
        "tags_attached": "còn nguyên tem mác không",
    },
    "en": {
        "used": "whether the item was worn or washed",
        "tags_attached": "whether the tags are still attached",
    },
}
BODY_FIELDS: dict[Language, dict[str, str]] = {
    "vi": {
        "height_cm": "chiều cao",
        "weight_kg": "cân nặng",
        "usual_size": "size thường mặc",
    },
    "en": {
        "height_cm": "your height",
        "weight_kg": "your weight",
        "usual_size": "the size you usually wear",
    },
}


@dataclass(frozen=True, slots=True)
class Ask:
    """A question rendered by code; ``options`` are data (names, sizes)."""

    kind: AskKind
    options: tuple[str, ...] = ()
    topics: tuple[Intent, ...] = ()

    def __post_init__(self) -> None:
        if self.kind in CHOICE_KINDS and not self.options:
            raise ValueError(f"a {self.kind} ask needs options")
        if self.kind is AskKind.MORE_TOPICS and not self.topics:
            raise ValueError("a more_topics ask needs topics")
        if self.kind is AskKind.ORDER_DETAILS and (
            not self.options or not set(self.options) <= set(ORDER_FIELDS["vi"])
        ):
            raise ValueError("an order_details ask names known order fields")
        if self.kind is AskKind.RETURN_CONDITION and (
            not self.options or not set(self.options) <= set(CONDITION_FIELDS["vi"])
        ):
            raise ValueError("a return_condition ask names known conditions")
        if self.kind is AskKind.BODY_MEASURES and (
            not self.options or not set(self.options) <= set(BODY_FIELDS["vi"])
        ):
            raise ValueError("a body_measures ask names known body fields")


@dataclass(frozen=True, slots=True)
class PriceClaim:
    product: str
    sku: str | None
    size: str | None
    color: str | None
    list_price: int
    final_price: int
    promotions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not 0 < self.final_price <= self.list_price:
            raise ValueError("a final price is positive and never above list")

    @property
    def discounted(self) -> bool:
        return self.final_price < self.list_price


@dataclass(frozen=True, slots=True)
class PolicyClaim:
    clause_id: str
    title: str
    text: str


Segment = Ask | PriceClaim | PolicyClaim | ServiceSegment | WriteSegment
SENTENCE_ENDS = (".", "!", "?", "…")


def vnd(amount: int, language: Language) -> str:
    """459000 -> "459.000đ" (vi) or "459,000 VND" (en)."""
    grouped = f"{amount:,}"
    return grouped.replace(",", ".") + "đ" if language == "vi" else f"{grouped} VND"


def _either(options: tuple[str, ...], word: str) -> str:
    if len(options) <= 1:
        return "".join(options)
    return ", ".join(options[:-1]) + f" {word} " + options[-1]


TOPICS: dict[Language, dict[Intent, str]] = {
    "vi": {
        Intent.PRODUCT_INFO: "thông tin sản phẩm",
        Intent.STOCK_CHECK: "tình trạng còn hàng",
        Intent.SIZE_ADVICE: "tư vấn size",
        Intent.ORDER_CAPTURE: "đặt hàng",
        Intent.ORDER_STATUS: "tình trạng đơn hàng",
        Intent.RETURN_EXCHANGE: "đổi trả",
        Intent.POLICY_FAQ: "chính sách của shop",
        Intent.COMPLAINT: "góp ý",
        Intent.SMALLTALK: "câu hỏi khác",
        Intent.OTHER: "câu hỏi khác",
    },
    "en": {
        Intent.PRODUCT_INFO: "product details",
        Intent.STOCK_CHECK: "availability",
        Intent.SIZE_ADVICE: "size advice",
        Intent.ORDER_CAPTURE: "placing an order",
        Intent.ORDER_STATUS: "your order status",
        Intent.RETURN_EXCHANGE: "returns and exchanges",
        Intent.POLICY_FAQ: "our policies",
        Intent.COMPLAINT: "your feedback",
        Intent.SMALLTALK: "something else",
        Intent.OTHER: "something else",
    },
}


def _label(claim: PriceClaim, language: Language) -> str:
    size_word, color_word = ("size", "màu") if language == "vi" else ("size", "in")
    parts = [claim.product]
    if claim.size:
        parts.append(f"{size_word} {claim.size}")
    if claim.color:
        parts.append(f"{color_word} {claim.color}")
    return " ".join(parts)


def _price(claim: PriceClaim, language: Language) -> str:
    label = _label(claim, language)
    final = vnd(claim.final_price, language)
    listed = vnd(claim.list_price, language)
    promo = f" ({', '.join(claim.promotions)})" if claim.promotions else ""
    if language == "vi":
        if claim.discounted:
            return f"{label} đang có giá {final}, giá gốc {listed}{promo} ạ."
        return f"{label} có giá {listed} ạ."
    if claim.discounted:
        return f"{label} is now {final}, down from {listed}{promo}."
    return f"{label} is {listed}."


def _policy(claim: PolicyClaim, language: Language) -> str:
    # Clause texts are authored in Vietnamese only; an English reply cites them as
    # they are until English renderings exist.
    if language == "vi":
        return f"theo chính sách mục {claim.clause_id} ({claim.title}): {claim.text}"
    return f"Under policy section {claim.clause_id} ({claim.title}): {claim.text}"


def _needed(body: tuple[str, ...], language: Language) -> str:
    """The missing body fields, saying how many the size tool still needs."""
    need = MIN_SIGNALS - (len(SIGNAL_FIELDS) - len(body))
    if need <= 1:
        return _either(body, "hoặc" if language == "vi" else "or")
    listed = ", ".join(body)
    if language == "vi":
        return f"ít nhất {need} trong các thông tin: {listed}"
    return f"at least {need} of: {listed}"


def _ask(ask: Ask, reg: Register, language: Language) -> str:
    s, a = reg.self_term, reg.addr_term
    topics = tuple(TOPICS[language][t] for t in ask.topics)
    body = (
        tuple(BODY_FIELDS[language][f] for f in ask.options)
        if (ask.kind is AskKind.BODY_MEASURES)
        else ()
    )
    fields = (
        tuple(ORDER_FIELDS[language][f] for f in ask.options)
        if ask.kind is AskKind.ORDER_DETAILS
        else tuple(CONDITION_FIELDS[language][f] for f in ask.options)
        if ask.kind is AskKind.RETURN_CONDITION
        else ()
    )
    if language == "vi":
        templates = {
            AskKind.ORDER_DETAILS: (
                f"{a} cho {s} xin {_either(fields, 'và')} để {s} lên đơn nha."
            ),
            AskKind.ORDER_ADDRESS: (
                f"{a} ghi giúp {s} địa chỉ đủ số nhà và đường, phường hoặc quận, "
                f"tỉnh hoặc thành phố, cách nhau bằng dấu phẩy nha."
            ),
            AskKind.CONFIRM_ORDER: (
                f'{a} trả lời "ok" để {s} gửi đơn cho nhân viên, hoặc cho {s} '
                f"biết cần sửa gì nha."
            ),
            AskKind.ORDER_CHANGE: f"{a} muốn sửa thông tin nào ạ?",
            AskKind.RECONFIRM: (
                f"thông tin vừa thay đổi, {a} xem lại giúp {s} và xác nhận lần nữa nha."
            ),
            AskKind.RETURN_ITEM: (
                f"{a} muốn đổi trả sản phẩm nào ạ: {_either(ask.options, 'hay')}?"
            ),
            AskKind.RETURN_REASON: (
                f"{a} cho {s} biết lý do đổi trả nha: sản phẩm lỗi, giao nhầm, "
                f"không vừa size hay đổi ý ạ?"
            ),
            AskKind.RETURN_CONDITION: (f"{a} cho {s} hỏi {_either(fields, 'và')} nha."),
            AskKind.CONFIRM_RETURN: (
                f'{a} trả lời "ok" để {s} gửi yêu cầu, hoặc cho {s} biết cần '
                f"sửa gì nha."
            ),
            AskKind.REPHRASE: f"{s} chưa hiểu rõ ý {a}, {a} nói rõ hơn giúp {s} nha.",
            AskKind.WHICH_PRODUCT: (
                f"{a} đang hỏi mẫu nào ạ: {_either(ask.options, 'hay')}?"
            ),
            AskKind.WHICH_SIZE: (
                f"{a} muốn xem size nào ạ: {_either(ask.options, 'hay')}?"
            ),
            AskKind.WHICH_COLOR: (
                f"mẫu này có màu {_either(ask.options, 'và')}, {a} muốn xem màu nào ạ?"
            ),
            AskKind.DESCRIBE_PRODUCT: (
                f"{s} chưa tìm thấy mẫu {a} nói, {a} mô tả thêm hoặc gửi mã "
                f"sản phẩm giúp {s} nha."
            ),
            AskKind.POLICY_UNCLEAR: (
                f"{a} nói rõ hơn giúp {s} là {a} đang hỏi về chính sách nào nha."
            ),
            AskKind.MORE_TOPICS: (
                f"{a} còn hỏi về {_either(topics, 'và')} nữa, {a} muốn {s} "
                f"trả lời phần nào tiếp ạ?"
            ),
            AskKind.ORDER_ID: (
                f"{a} cho {s} xin mã đơn hàng (dạng LS-12345) để {s} kiểm tra "
                f"giúp {a} nha."
            ),
            AskKind.PHONE_LAST4: (
                f"{a} cho {s} xin 4 số cuối số điện thoại đặt hàng để {s} xác "
                f"minh đơn nha."
            ),
            AskKind.ORDER_NOT_VERIFIED: (
                f"{s} chưa xác minh được đơn này, {a} kiểm tra lại giúp {s} mã "
                f"đơn và 4 số cuối số điện thoại đặt hàng nha."
            ),
            AskKind.BODY_MEASURES: (
                f"{a} cho {s} xin thêm {_needed(body, 'vi')} để {s} tư vấn "
                f"size chuẩn hơn nha."
            ),
        }
    else:
        templates = {
            AskKind.REPHRASE: (
                "Sorry, could you tell us a bit more about what you need?"
            ),
            AskKind.WHICH_PRODUCT: (
                f"Which item do you mean: {_either(ask.options, 'or')}?"
            ),
            AskKind.WHICH_SIZE: (
                f"Which size would you like: {_either(ask.options, 'or')}?"
            ),
            AskKind.WHICH_COLOR: (
                f"It comes in {_either(ask.options, 'and')}; which color would "
                f"you like?"
            ),
            AskKind.DESCRIBE_PRODUCT: (
                "We could not find that item; could you describe it or send its "
                "product code?"
            ),
            AskKind.POLICY_UNCLEAR: "Which of our policies are you asking about?",
            AskKind.MORE_TOPICS: (
                f"You also asked about {_either(topics, 'and')}; which should we "
                f"answer next?"
            ),
            AskKind.ORDER_ID: (
                "Could you send your order number (like LS-12345) so we can check?"
            ),
            AskKind.PHONE_LAST4: (
                "Could you send the last 4 digits of the phone number on the order?"
            ),
            AskKind.ORDER_NOT_VERIFIED: (
                "We could not verify that order; please check the order number and "
                "the last 4 digits of the phone number on it."
            ),
            AskKind.ORDER_DETAILS: (
                f"Could you send {_either(fields, 'and')} so we can place the order?"
            ),
            AskKind.ORDER_ADDRESS: (
                "Please write the full address: street, ward or district, city, "
                "separated by commas."
            ),
            AskKind.CONFIRM_ORDER: (
                'Reply "ok" to send the order to our staff, or tell us what to change.'
            ),
            AskKind.ORDER_CHANGE: "What would you like to change?",
            AskKind.RECONFIRM: "Something changed; please check and confirm again.",
            AskKind.RETURN_ITEM: (
                f"Which item would you like to return: {_either(ask.options, 'or')}?"
            ),
            AskKind.RETURN_REASON: (
                "Why are you returning it: a defect, a wrong item, the size, or a "
                "change of mind?"
            ),
            AskKind.RETURN_CONDITION: f"Could you tell us {_either(fields, 'and')}?",
            AskKind.CONFIRM_RETURN: (
                'Reply "ok" to send the request, or tell us what to change.'
            ),
            AskKind.BODY_MEASURES: (
                f"Could you tell us {_needed(body, 'en')} so we can suggest a size?"
            ),
        }
    return templates[ask.kind]


def _sentence(segment: Segment, reg: Register, language: Language) -> str:
    if isinstance(segment, PriceClaim):
        return _price(segment, language)
    if isinstance(segment, PolicyClaim):
        return _policy(segment, language)
    if isinstance(segment, Ask):
        return _ask(segment, reg, language)
    if isinstance(segment, WRITE_TYPES):
        return write_sentence(segment, reg, language)
    return service_sentence(segment, reg, language)


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _closed(text: str) -> str:
    """Authored texts may lack final punctuation; the next sentence must not run on."""
    stripped = text.rstrip()
    return stripped if stripped.endswith(SENTENCE_ENDS) else stripped + "."


def sentences(
    segments: tuple[Segment, ...], reg: Register, language: Language
) -> tuple[str, ...]:
    """One sentence per segment, as the message shows it: Vietnamese opens with
    "Dạ", every later sentence capitalised (the evaluation maps them back)."""
    if not segments:
        raise ValueError("nothing to render")
    closed = [_closed(_sentence(s, reg, language)) for s in segments]
    if language == "vi":
        return ("Dạ " + closed[0], *map(_capital, closed[1:]))
    return tuple(map(_capital, closed))


def render(segments: tuple[Segment, ...], reg: Register, language: Language) -> str:
    """One message: the segments' sentences, in order."""
    return " ".join(sentences(segments, reg, language))
