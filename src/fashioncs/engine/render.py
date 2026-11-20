"""Reply segments and their code-owned rendering.

Every fact a customer reads comes from a typed segment rendered here from tool
results; no model text reaches this module. This slice covers the segments the
controller produces so far: a price claim, a policy clause claim and the asks.

Price rule (coordinator decision, 2026-11-21): when the price the customer pays is
below the list price, the reply shows both, so a customer who filtered on the sale
price is never surprised by a higher number elsewhere. A member-tier discount
counts the same as a promotion here: the claim renders whatever ``get_price``
returned for this caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fashioncs.engine.register import Register
from fashioncs.engine.understanding import Intent, Language


class AskKind(StrEnum):
    REPHRASE = "rephrase"
    WHICH_PRODUCT = "which_product"
    WHICH_SIZE = "which_size"
    WHICH_COLOR = "which_color"
    DESCRIBE_PRODUCT = "describe_product"
    POLICY_UNCLEAR = "policy_unclear"
    MORE_TOPICS = "more_topics"


CHOICE_KINDS = frozenset(
    {AskKind.WHICH_PRODUCT, AskKind.WHICH_SIZE, AskKind.WHICH_COLOR}
)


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


Segment = Ask | PriceClaim | PolicyClaim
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


def _ask(ask: Ask, reg: Register, language: Language) -> str:
    s, a = reg.self_term, reg.addr_term
    topics = tuple(TOPICS[language][t] for t in ask.topics)
    if language == "vi":
        templates = {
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
        }
    return templates[ask.kind]


def _sentence(segment: Segment, reg: Register, language: Language) -> str:
    if isinstance(segment, PriceClaim):
        return _price(segment, language)
    if isinstance(segment, PolicyClaim):
        return _policy(segment, language)
    return _ask(segment, reg, language)


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _closed(text: str) -> str:
    """Authored texts may lack final punctuation; the next sentence must not run on."""
    stripped = text.rstrip()
    return stripped if stripped.endswith(SENTENCE_ENDS) else stripped + "."


def render(segments: tuple[Segment, ...], reg: Register, language: Language) -> str:
    """One message: Vietnamese opens with "Dạ", every later sentence capitalised."""
    if not segments:
        raise ValueError("nothing to render")
    sentences = [_closed(_sentence(s, reg, language)) for s in segments]
    if language == "vi":
        return " ".join(["Dạ " + sentences[0], *map(_capital, sentences[1:])])
    return " ".join(map(_capital, sentences))
