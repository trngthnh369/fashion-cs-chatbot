"""The complaint flow: detection, routing, the handoff intent and the fixed text."""

from __future__ import annotations

import pytest

from engine_support import FakeWrites, controller, output
from fashioncs.engine.commit import build_intent, execute
from fashioncs.engine.controller import TurnInput
from fashioncs.engine.drafts import CommitRequest
from fashioncs.engine.register import DEFAULT, Register
from fashioncs.engine.render import render
from fashioncs.engine.routing import MAX_FLOWS, Flow, complaint_phrase
from fashioncs.engine.understanding import EntitiesOutput, Intent
from fashioncs.engine.write_claims import ComplaintHandedOff, ComplaintHeard
from fashioncs.tools.base import Err, ErrorCode
from fashioncs.tools.handoff import HandoffReason, Priority, handoff_key

CONV = "fb:page:complaint"
# Words a reply must never use: no compensation, refund or discount promise.
COMPENSATION = ("đền bù", "bồi thường", "hoàn tiền", "voucher", "giảm giá", "refund",
                "compensat", "discount", "free")  # fmt: skip


async def test_a_complaint_hands_off_at_once_and_asks_for_the_order_id() -> None:
    engine, tools, _ = controller(output((Intent.COMPLAINT, 0.9), sentiment="negative"))

    outcome = await engine.handle(TurnInput("giao hàng chậm quá, thất vọng ghê"))

    assert outcome.segments == (ComplaintHeard(ask_order_id=True),)
    assert outcome.commit is not None
    assert outcome.commit.kind == "handoff"
    assert outcome.commit.payload["reason_code"] == HandoffReason.COMPLAINT.value
    assert outcome.commit.payload["priority"] == Priority.HIGH.value
    assert "Mã đơn: chưa có" in outcome.commit.payload["summary"]
    assert tools.calls == []  # no order lookup, no fact in the reply


async def test_an_order_id_in_the_complaint_is_collected_not_looked_up() -> None:
    engine, tools, _ = controller(
        output(
            (Intent.COMPLAINT, 0.9),
            sentiment="negative",
            entities=EntitiesOutput(order_id="LS-90001"),
        )
    )

    outcome = await engine.handle(TurnInput("đơn LS-90001 giao sai màu, bức xúc quá"))

    assert outcome.segments == (ComplaintHeard(ask_order_id=False),)
    assert outcome.commit is not None
    summary = outcome.commit.payload["summary"]
    assert "LS-90001 (khách nêu trong tin nhắn)" in summary
    assert "bức xúc" not in summary  # customer words stay in the transcript
    assert tools.calls == []


@pytest.mark.parametrize(
    "text", ["khiếu nại", "khieu nai", "Thất vọng quá!", "that vong", "so disappointed"]
)
def test_a_complaint_phrase_is_read_folded(text: str) -> None:
    assert complaint_phrase(text)


@pytest.mark.parametrize(
    "text",
    [
        "áo tê tê",
        "chán",
        "thái",
        "giao chậm",
        "thái độ nhân viên tốt nhưng giao chậm",  # "thai do" is not a phrase
        "chán quá, chưa biết mặc gì",  # bored, not a complaint
        "té quá trời",  # folds onto "te qua"
        "không thất vọng đâu shop",  # negated
        "chẳng khiếu nại gì cả",  # negated
        "not terrible at all",
    ],
)
def test_ambiguous_or_negated_words_are_not_complaint_phrases(text: str) -> None:
    assert not complaint_phrase(text)


async def test_negative_sentiment_with_a_complaint_phrase_routes_to_the_complaint() -> (
    None
):
    engine, _, _ = controller(output((Intent.PRODUCT_INFO, 0.9), sentiment="negative"))

    outcome = await engine.handle(TurnInput("ao nay mac that vong qua"))

    assert outcome.decision.flows[0] is Flow.COMPLAINT
    assert outcome.commit is not None
    assert outcome.commit.kind == "handoff"


@pytest.mark.parametrize(
    ("sentiment", "text"),
    [
        ("negative", "áo này còn size M không"),
        ("neutral", "khiếu nại gì đâu, hỏi thôi"),
    ],
)
async def test_sentiment_or_a_phrase_alone_is_not_a_complaint(
    sentiment: str, text: str
) -> None:
    engine, _, _ = controller(output((Intent.PRODUCT_INFO, 0.9), sentiment=sentiment))

    outcome = await engine.handle(TurnInput(text))

    assert Flow.COMPLAINT not in outcome.decision.flows
    assert outcome.commit is None


async def test_a_complaint_is_never_deferred_behind_other_requests() -> None:
    engine, _, _ = controller(
        output(
            (Intent.PRODUCT_INFO, 0.95),
            (Intent.STOCK_CHECK, 0.9),
            (Intent.COMPLAINT, 0.7),
            sentiment="negative",
        )
    )

    outcome = await engine.handle(TurnInput("áo này giá sao, còn hàng không, chán quá"))

    assert outcome.decision.flows[0] is Flow.COMPLAINT
    assert len(outcome.decision.flows) == MAX_FLOWS
    assert outcome.commit is not None
    assert outcome.commit.kind == "handoff"


def _request() -> CommitRequest:
    return CommitRequest(
        kind="handoff",
        payload={
            "reason_code": "complaint",
            "priority": "high",
            "summary": "Khách khiếu nại, ưu tiên cao.",
            "draft_id": None,
        },
        version=0,
    )


async def test_the_complaint_ticket_is_one_idempotent_handoff() -> None:
    writes = FakeWrites()
    intent = build_intent(_request(), CONV, inbound_hwm=7, inbound_seq=7)

    result = await execute(writes, CONV, intent)

    assert result.status == "done"
    assert result.handed_off
    assert result.segments == (ComplaintHandedOff(),)
    assert writes.names() == ["handoff_to_staff"]
    ticket = writes.calls[0][1]
    assert ticket.transcript_ref == f"conversation:{CONV}@7"
    assert intent.key == handoff_key(CONV, ticket)


@pytest.mark.parametrize(
    ("code", "status"),
    [(ErrorCode.UNAVAILABLE, "failed"), (ErrorCode.FORBIDDEN, "rejected")],
)
async def test_a_failed_complaint_handoff_is_kept_not_escalated(
    code: ErrorCode, status: str
) -> None:
    writes = FakeWrites(handoff=Err(code=code, message="x", retryable=False))
    intent = build_intent(_request(), CONV, inbound_hwm=7, inbound_seq=7)

    result = await execute(writes, CONV, intent)

    assert result.status == status
    assert writes.names() == ["handoff_to_staff"]  # no second handoff about it


@pytest.mark.parametrize("language", ["vi", "en"])
@pytest.mark.parametrize("ask", [True, False])
@pytest.mark.parametrize("register", [DEFAULT, Register("em", "chị")])
def test_the_complaint_reply_promises_no_compensation(
    language: str, ask: bool, register: Register
) -> None:
    text = render(
        (ComplaintHeard(ask_order_id=ask), ComplaintHandedOff()),
        register,
        language,  # type: ignore[arg-type]
    ).lower()

    assert not any(word in text for word in COMPENSATION)
    assert ("mã đơn" in text or "order number" in text) is ask
