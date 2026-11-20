"""Stock, size, order-status and small-talk segments, rendered by code.

Same rules as ``engine.render``: every value comes from a tool result or from the
customer's own words (height and weight are echoed back as given), never from the
model. Stock is spoken of by status only, never by quantity. Order dates are shown
as Vietnam-local calendar dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from fashioncs.domain.sizing import Confidence, SizeReason
from fashioncs.engine.register import Register
from fashioncs.engine.understanding import Language
from fashioncs.tools.stock import StockStatus


class PhraseKind(StrEnum):
    GREETING = "greeting"
    OFF_TOPIC = "off_topic"


@dataclass(frozen=True, slots=True)
class Phrase:
    """A vetted chat line from the code-owned phrase bank."""

    kind: PhraseKind


@dataclass(frozen=True, slots=True)
class StockClaim:
    product: str
    size: str | None
    color: str | None
    online: StockStatus
    stores: tuple[str, ...]  # stores where this variant is in stock (or low)


MEASURES: dict[Language, dict[str, str]] = {
    "vi": {"chest": "ngực", "waist": "eo", "hip": "mông", "length": "dài"},
    "en": {"chest": "chest", "waist": "waist", "hip": "hip", "length": "length"},
}


@dataclass(frozen=True, slots=True)
class SizeClaim:
    product: str
    size: str
    alternatives: tuple[str, ...]
    measurements: tuple[tuple[str, int], ...]  # (measure, cm) of ``size``
    height_cm: int | None
    weight_kg: int | None
    # From the size tool: how sure it is, and why (``domain.sizing``).
    confidence: Confidence = Confidence.HIGH
    reason: SizeReason = SizeReason.ALL_SIGNALS_AGREE

    @property
    def hedged(self) -> bool:
        """The tool is not sure: the reply must not say the size fits."""
        return self.confidence is Confidence.LOW

    def __post_init__(self) -> None:
        unknown = {m for m, _ in self.measurements} - set(MEASURES["vi"])
        if unknown:
            raise ValueError(f"unknown measurements {sorted(unknown)}")


ORDER_STATUS_LABELS: dict[Language, dict[str, str]] = {
    "vi": {
        "placed": "đã được ghi nhận",
        "confirmed": "đã được xác nhận",
        "packed": "đã được đóng gói",
        "shipped": "đang được giao",
        "ready_for_pickup": "đã sẵn sàng để nhận tại cửa hàng",
        "delivered": "đã được giao thành công",
        "delivery_failed": "giao chưa thành công",
        "cancelled": "đã bị hủy",
        "returned": "đã được hoàn trả",
    },
    "en": {
        "placed": "has been received",
        "confirmed": "has been confirmed",
        "packed": "has been packed",
        "shipped": "is on its way",
        "ready_for_pickup": "is ready for pickup in store",
        "delivered": "has been delivered",
        "delivery_failed": "could not be delivered",
        "cancelled": "has been cancelled",
        "returned": "has been returned",
    },
}
# An ETA is only worth stating while the order is still moving.
ETA_STATUSES = frozenset({"placed", "confirmed", "packed", "shipped"})


@dataclass(frozen=True, slots=True)
class OrderClaim:
    order_id: str
    status: str
    eta: date | None  # Vietnam-local delivery date
    carrier: str | None
    tracking_code: str | None

    def __post_init__(self) -> None:
        if self.status not in ORDER_STATUS_LABELS["vi"]:
            raise ValueError(f"no label for order status {self.status!r}")


ServiceSegment = Phrase | StockClaim | SizeClaim | OrderClaim


def _either(options: tuple[str, ...], word: str) -> str:
    if len(options) <= 1:
        return "".join(options)
    return ", ".join(options[:-1]) + f" {word} " + options[-1]


def _variant(claim: StockClaim, language: Language) -> str:
    parts = [claim.product]
    if claim.size:
        parts.append(f"size {claim.size}")
    if claim.color:
        parts.append(f"{'màu' if language == 'vi' else 'in'} {claim.color}")
    return " ".join(parts)


def stock_sentence(claim: StockClaim, language: Language) -> str:
    label = _variant(claim, language)
    vi = language == "vi"
    stores = _either(claim.stores, "và" if vi else "and")
    if claim.online is StockStatus.OUT:
        if not claim.stores:
            return f"{label} hiện đã hết hàng ạ." if vi else f"{label} is sold out."
        if vi:
            return f"{label} tạm hết ở kho online, cửa hàng {stores} vẫn còn ạ."
        return f"{label} is out of stock online but available at {stores}."
    online = (
        ("hiện còn hàng ở kho online" if vi else "is in stock online")
        if claim.online is StockStatus.IN_STOCK
        else ("ở kho online chỉ còn ít" if vi else "is running low online")
    )
    if not claim.stores:
        return f"{label} {online} ạ." if vi else f"{label} {online}."
    if vi:
        return f"{label} {online}, cửa hàng {stores} cũng còn ạ."
    return f"{label} {online}, and also available at {stores}."


def _given(claim: SizeClaim, vi: bool) -> list[str]:
    given = []
    if claim.height_cm is not None:
        given.append(
            f"chiều cao {claim.height_cm}cm" if vi else f"{claim.height_cm} cm tall"
        )
    if claim.weight_kg is not None:
        given.append(f"cân nặng {claim.weight_kg}kg" if vi else f"{claim.weight_kg} kg")
    return given


def size_sentence(claim: SizeClaim, reg: Register, language: Language) -> str:
    """The size as sure as the tool is: a fit, the nearest size, or one size."""
    vi = language == "vi"
    a = reg.addr_term
    names = MEASURES[language]
    sizes = ", ".join(f"{names[m]} {cm}cm" for m, cm in claim.measurements)
    chart = f" ({sizes})" if sizes else ""
    alt = _either(claim.alternatives, "hoặc" if vi else "or")
    given = _given(claim, vi)
    if claim.reason is SizeReason.ONE_SIZE:
        if vi:
            return f"{claim.product} là sản phẩm một size{chart} ạ."
        return f"The {claim.product} comes in one size{chart}."
    if claim.hedged:
        if vi:
            lead = f"với {' và '.join(given)}, " if given else ""
            return (
                f"{lead}size gần nhất của {claim.product} là size {claim.size}"
                f"{chart}, nhưng số đo của {a} chưa khớp hẳn bảng size nên {a} cân "
                f"nhắc kỹ trước khi chọn nha."
            )
        lead = f"At {' and '.join(given)}, " if given else ""
        return (
            f"{lead}the nearest size of the {claim.product} is {claim.size}{chart}, "
            f"but your measurements do not match the chart closely, so please "
            f"check before choosing."
        )
    if vi:
        lead = f"với {' và '.join(given)}, " if given else ""
        wear = f"{a} mặc {claim.product} size {claim.size}"
        text = f"{lead}{wear} là vừa{chart} ạ."
        if claim.alternatives:
            text += f" {a.capitalize()} cũng có thể cân nhắc size {alt}."
        return text
    lead = f"At {' and '.join(given)}, " if given else ""
    text = f"{lead}size {claim.size} of the {claim.product} should fit{chart}."
    if claim.alternatives:
        text += f" Size {alt} is also worth a try."
    return text


def order_sentence(claim: OrderClaim, language: Language) -> str:
    vi = language == "vi"
    label = ORDER_STATUS_LABELS[language][claim.status]
    parts = [
        f"đơn {claim.order_id} {label}" if vi else f"Order {claim.order_id} {label}"
    ]
    if claim.eta is not None and claim.status in ETA_STATUSES:
        # "23/11/2026" reads both ways in English; spell the month out there.
        day = claim.eta.strftime("%d/%m/%Y" if vi else "%d %b %Y")
        parts.append(f"dự kiến giao ngày {day}" if vi else f"expected on {day}")
    if claim.carrier and claim.status == "shipped":
        code = (
            f", mã vận đơn {claim.tracking_code}"
            if vi
            else f", tracking {claim.tracking_code}"
        )
        tracking = code if claim.tracking_code else ""
        parts.append(
            f"đơn vị vận chuyển {claim.carrier}{tracking}"
            if vi
            else f"carrier {claim.carrier}{tracking}"
        )
    return ", ".join(parts) + (" ạ." if vi else ".")


def phrase_sentence(phrase: Phrase, reg: Register, language: Language) -> str:
    s, a = reg.self_term, reg.addr_term
    if language == "vi":
        if phrase.kind is PhraseKind.GREETING:
            return f"{s} chào {a} ạ! {a.capitalize()} cần {s} hỗ trợ gì không ạ?"
        return (
            f"phần này {s} chưa hỗ trợ được ạ. {a.capitalize()} cần hỏi về sản phẩm, "
            f"size, đơn hàng hay chính sách của shop thì {s} giúp ngay nha."
        )
    if phrase.kind is PhraseKind.GREETING:
        return "Hello! How can we help you today?"
    return (
        "We can't help with that here, but we're happy to help with products, "
        "sizes, orders or our policies."
    )


def service_sentence(segment: ServiceSegment, reg: Register, language: Language) -> str:
    if isinstance(segment, StockClaim):
        return stock_sentence(segment, language)
    if isinstance(segment, SizeClaim):
        return size_sentence(segment, reg, language)
    if isinstance(segment, OrderClaim):
        return order_sentence(segment, language)
    return phrase_sentence(segment, reg, language)
