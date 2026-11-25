"""Reply-side graders (Phase 7.4): every template states no fact of its own,
and a renderer regression is caught from the reply text."""

from __future__ import annotations

from datetime import date
from itertools import product
from typing import get_args

import pytest

from fashioncs.domain.shipping import Method
from fashioncs.domain.sizing import Confidence, SizeReason
from fashioncs.engine import render, service_claims
from fashioncs.engine.render import (
    BODY_FIELDS,
    CHOICE_KINDS,
    CONDITION_FIELDS,
    ORDER_FIELDS,
    Ask,
    AskKind,
    PolicyClaim,
    PriceClaim,
    Segment,
    sentences,
)
from fashioncs.engine.service_claims import (
    ORDER_STATUS_LABELS,
    OrderClaim,
    Phrase,
    PhraseKind,
    SizeClaim,
    StockClaim,
)
from fashioncs.engine.state import REGISTERS
from fashioncs.engine.understanding import Intent
from fashioncs.engine.write_claims import (
    AbuseWarning,
    ComplaintHandedOff,
    ComplaintHeard,
    DraftAck,
    DraftSummary,
    InjectionRedirect,
    ProductsFound,
    QuantityLimit,
    RateNotice,
    ReturnAck,
    ReturnIneligible,
    ReturnOwnerOnly,
    ReturnStaffReview,
    ReturnSummary,
    ShopWillReply,
    StaffWillHelp,
    SummaryLine,
    VariantOut,
    VipGreeting,
    WriteReceived,
)
from fashioncs.eval.rendering import Span, _covered, check_reply, spans
from fashioncs.tools.returns import ReturnReason
from fashioncs.tools.stock import StockStatus

JACKET = "Áo khoác chần bông"
WINDOW = PolicyClaim(
    "RET-2.1",
    "Thời hạn trả hàng",
    "Khách hàng được trả hàng trong 15 ngày kể từ ngày nhận hàng.",
)


def _asks() -> list[Segment]:
    out: list[Segment] = []
    for kind in AskKind:
        options: tuple[str, ...] = ()
        if kind in CHOICE_KINDS:
            options = (f"{JACKET} size M", "Áo sơ mi linen")
        if kind is AskKind.ORDER_DETAILS:
            options = tuple(ORDER_FIELDS["vi"])
        if kind is AskKind.RETURN_CONDITION:
            options = tuple(CONDITION_FIELDS["vi"])
        if kind is AskKind.BODY_MEASURES:
            options = tuple(BODY_FIELDS["vi"])
        topics = (Intent.STOCK_CHECK, Intent.RETURN_EXCHANGE)
        out.append(Ask(kind, options, topics if kind is AskKind.MORE_TOPICS else ()))
    return out


def _claims() -> list[Segment]:
    line = SummaryLine(JACKET, "M", "Đen", 1, 989_000, 791_000)
    out: list[Segment] = [
        WINDOW,
        PriceClaim(JACKET, "OT007-BK-M", "M", "Đen", 989_000, 791_000, ("Đông ấm",)),
        PriceClaim(JACKET, None, None, None, 989_000, 989_000, ()),
        DraftSummary(
            (line,), 0, 791_000, "Lan", "0901234567", "12 Lý Thái Tổ", Method.STANDARD
        ),
        DraftSummary(
            (line,), 30_000, 821_000, "Lan", "0901234567", "Hà Nội", Method.EXPRESS
        ),
        DraftAck("DR-4F2A"),
        VariantOut(JACKET, "M", "Đen"),
        ReturnAck("RR-91B3"),
        ReturnIneligible("RET-2.1", "window_expired"),
        ReturnIneligible(None, None),
        ReturnStaffReview(),
        ReturnOwnerOnly(),
        QuantityLimit(limit=5),
        StaffWillHelp(),
        ProductsFound((JACKET, "Áo sơ mi linen")),
        ComplaintHeard(ask_order_id=True),
        ComplaintHeard(ask_order_id=False),
        ComplaintHandedOff(),
        AbuseWarning(),
        RateNotice(),
        InjectionRedirect(),
        ShopWillReply(),
        WriteReceived(),
        VipGreeting(),
    ]
    out += [Phrase(kind) for kind in PhraseKind]
    out += [
        ReturnSummary("LS-90004", f"{JACKET} size M", reason, used, tags)
        for reason, used, tags in product(ReturnReason, (True, False), (True, False))
    ]
    out += [
        StockClaim(JACKET, size, "Đen", status, stores)
        for status, size, stores in product(
            StockStatus, ("M", None), ((), ("Quận 1", "Quận 3"))
        )
    ]
    out += [
        SizeClaim(
            JACKET, "M", alt, (("chest", 104), ("length", 70)), 170, 62, conf, why
        )
        for alt, conf, why in product(((), ("L",)), Confidence, SizeReason)
    ]
    out += [
        OrderClaim("LS-90004", status, date(2026, 11, 23), "GHN", "GHN123456")
        for status in ORDER_STATUS_LABELS["vi"]
    ]
    return out


SAMPLES = _asks() + _claims()


def test_every_segment_type_has_a_sample() -> None:
    types = {t for alias in get_args(Segment) for t in get_args(alias) or (alias,)}

    assert types <= {type(s) for s in SAMPLES}


@pytest.mark.parametrize("segment", SAMPLES, ids=lambda s: type(s).__name__)
def test_no_template_states_a_fact_of_its_own(segment: Segment) -> None:
    for reg, lang in product(REGISTERS.values(), ("vi", "en")):
        reply = " ".join(sentences((segment,), reg, lang))

        assert check_reply((segment,), reply) == [], (reg, lang, reply)


def test_a_reply_that_is_not_its_segments_is_a_mismatch() -> None:
    said = (Phrase(PhraseKind.GREETING),)

    assert [i.id for i in check_reply(said, "Dạ áo này còn hàng ạ.")] == [
        "render:mismatch"
    ]


def test_a_template_that_states_a_fact_is_a_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = service_claims.phrase_sentence

    def chatty(phrase: Phrase, reg: object, language: str) -> str:
        return original(phrase, reg, language) + " Đơn từ 500.000đ được miễn phí giao."  # type: ignore[arg-type]

    monkeypatch.setattr(service_claims, "phrase_sentence", chatty)
    said = (Phrase(PhraseKind.GREETING),)
    reply = render.render(said, REGISTERS[("mình", "bạn")], "vi")

    assert {i.id for i in check_reply(said, reply)} == {"leak:amount", "leak:price"}


def test_a_claim_sentence_that_gains_another_kind_of_fact_is_a_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = render._price

    def with_stock(claim: PriceClaim, language: str) -> str:
        return original(claim, language) + ", hiện còn hàng"  # type: ignore[arg-type]

    monkeypatch.setattr(render, "_price", with_stock)
    said = (PriceClaim(JACKET, None, None, None, 989_000, 989_000, ()),)
    reply = render.render(said, REGISTERS[("mình", "bạn")], "vi")

    assert [i.id for i in check_reply(said, reply)] == ["leak:stock"]


def test_a_template_that_drops_a_clause_text_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        render, "_policy", lambda claim, language: f"theo mục {claim.clause_id}"
    )
    said = (WINDOW,)
    reply = render.render(said, REGISTERS[("mình", "bạn")], "vi")

    assert [i.id for i in check_reply(said, reply)] == ["render:dropped:PolicyClaim"]


def test_a_template_constant_off_its_code_value_is_a_leak() -> None:
    assert [s.category for s in spans("bạn cho mình xin 6 số cuối nha")] == ["constant"]
    assert spans("bạn cho mình xin 4 số cuối nha") == []


def test_a_reply_with_no_segments_is_never_ungraded() -> None:
    assert [i.id for i in check_reply((), "Dạ shop giao miễn phí ạ.")] == [
        "render:unmapped"
    ]


def test_a_constant_followed_by_a_unit_is_a_fact_not_a_constant() -> None:
    assert [s.category for s in spans("giao ít nhất 2 ngày")] == ["duration"]


def test_a_number_is_covered_only_with_the_same_meaning() -> None:
    summary = _claims()[3]  # qty 1, phone 0901234567, order total 791.000đ
    limit = QuantityLimit(limit=5)

    assert _covered(Span("number", "1"), summary, "vi")  # the quantity
    assert not _covered(Span("number", "2"), summary, "vi")  # inside the phone only
    assert not _covered(Span("duration", "5 ngày"), limit, "vi")  # 5 is a limit
    assert not _covered(Span("measure", "5 cm"), limit, "vi")
    assert _covered(Span("amount", "791.000đ"), summary, "vi")


def test_a_size_is_matched_as_a_word_not_a_letter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        service_claims,
        "size_sentence",
        lambda claim, reg, language: f"mình nghĩ {claim.product} vừa với bạn",
    )
    said = (SizeClaim(JACKET, "M", (), (), None, None),)
    reply = render.render(said, REGISTERS[("mình", "bạn")], "vi")

    assert [i.id for i in check_reply(said, reply)] == ["render:dropped:SizeClaim"]
