"""The complaint flow (Phase 5, exception-matrix row 5).

A complaint goes to staff at once, as a high-priority ticket: waiting for an order
id first would lose a complaint whose customer never answers. The reply apologises,
says staff take it from here, and asks for the order id when the message carried
none; the answer then reaches staff, who hold the conversation from that point.

What the bot does not do: look the order up, state an order fact, promise any
compensation or outcome. The ticket's summary is built from state (reason,
priority, order id, sentiment, intents, open drafts); the customer's words stay
in the turns table, pointed to by the ticket's ``transcript_ref``.

Detection is the complaint intent, or a negative sentiment the model proposes
corroborated in code by a complaint phrase in the customer's own words (folded,
so "khieu nai" and "khiếu nại" both count). Sentiment alone never routes here.
"""

from __future__ import annotations

from fashioncs.engine.drafts import CommitRequest
from fashioncs.engine.gateway import FlowResult, ToolGateway
from fashioncs.engine.memory import Memory
from fashioncs.engine.routing import MIN_CONFIDENCE, Flow
from fashioncs.engine.understanding import Intent, Understanding, order_ids_in
from fashioncs.engine.write_claims import ComplaintHeard
from fashioncs.tools.handoff import HandoffReason, Priority

NO_DRAFT_VERSION = 0


def _summary(u: Understanding, memory: Memory) -> str:
    """What staff read first; facts from code-owned state only, no customer text."""
    order_id = u.entities.order_id
    if order_id is None:
        order = "chưa có (đã xin khách)"
    elif order_id in order_ids_in(u.text):
        order = f"{order_id} (khách nêu trong tin nhắn)"
    else:
        order = f"{order_id} (khách nêu trước đó)"
    intents = ", ".join(i.name.value for i in u.intents) or "không rõ"
    drafts = [
        label
        for label, draft in (("đơn nháp", memory.order), ("đổi trả", memory.ret))
        if draft is not None
    ]
    open_drafts = ", ".join(drafts) if drafts else "không"
    stated = any(
        i.name is Intent.COMPLAINT and i.confidence >= MIN_CONFIDENCE for i in u.intents
    )
    trigger = "ý định khiếu nại" if stated else "cảm xúc tiêu cực và cụm từ khiếu nại"
    return (
        "Khách khiếu nại, ưu tiên cao. "
        f"Nhận diện: {trigger}. "
        f"Mã đơn: {order}. "
        f"Cảm xúc: {u.sentiment}. "
        f"Ý định đọc được: {intents}. "
        f"Đang soạn dở: {open_drafts}. "
        "Nội dung tin nhắn: xem transcript_ref."
    )


async def complaint(u: Understanding, tools: ToolGateway, memory: Memory) -> FlowResult:
    """Apologise, ask for the order id if missing, hand off with priority high."""
    del tools  # reads nothing: no order fact may reach the reply
    request = CommitRequest(
        kind="handoff",
        payload={
            "reason_code": HandoffReason.COMPLAINT.value,
            "priority": Priority.HIGH.value,
            "summary": _summary(u, memory),
            "draft_id": None,
        },
        version=NO_DRAFT_VERSION,
    )
    heard = ComplaintHeard(ask_order_id=u.entities.order_id is None)
    return FlowResult(Flow.COMPLAINT, (heard,), "committing", commit=request)
