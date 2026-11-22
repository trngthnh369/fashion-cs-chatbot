"""The tickets a guard opens: VIP routing and the closed 24-hour window.

Both summaries are built from code-owned facts only (ids, tier, why), never from
the customer's words: staff read those through the ticket's ``transcript_ref``.
"""

from __future__ import annotations

from fashioncs.engine.commit import transcript_ref
from fashioncs.engine.drafts import CommitRequest
from fashioncs.guards.pre import Vip
from fashioncs.tools.handoff import HandoffInput, HandoffReason, Priority

NO_DRAFT_VERSION = 0


def vip_request(vip: Vip) -> CommitRequest:
    """A VIP goes to staff at once (exception-matrix row 7), through the commit."""
    summary = (
        f"Khách VIP, hạng {vip.tier}. Mã khách: {vip.customer_id}. "
        "Bot chuyển ngay, chưa xử lý yêu cầu. "
        "Nội dung tin nhắn: xem transcript_ref."
    )
    return CommitRequest(
        kind="handoff",
        payload={
            "reason_code": HandoffReason.VIP.value,
            "priority": Priority.HIGH.value,
            "summary": summary,
            "draft_id": None,
        },
        version=NO_DRAFT_VERSION,
    )


def stopped_request(reason: HandoffReason, intents: tuple[str, ...]) -> CommitRequest:
    """The bot stops calling the model (cost cap or refusal): staff take over."""
    why = {
        HandoffReason.COST_CAP: "Hội thoại chạm ngưỡng chi phí, bot dừng gọi mô hình.",
        HandoffReason.MODEL_REFUSED: "Mô hình từ chối xử lý tin nhắn.",
    }[reason]
    read = ", ".join(intents) or "không rõ"
    summary = f"{why} Ý định đọc được: {read}. Nội dung tin nhắn: xem transcript_ref."
    return CommitRequest(
        kind="handoff",
        payload={
            "reason_code": reason.value,
            "priority": Priority.NORMAL.value,
            "summary": summary,
            "draft_id": None,
        },
        version=NO_DRAFT_VERSION,
    )


def window_ticket(conversation_id: str, inbound_hwm: int) -> HandoffInput:
    """The bot may no longer answer: staff can, with the human-agent tag."""
    return HandoffInput(
        reason_code=HandoffReason.OUTSIDE_WINDOW,
        priority=Priority.NORMAL,
        summary=(
            "Ngoài cửa sổ 24 giờ: bot không gửi được câu trả lời. Nhân viên trả lời "
            "bằng thẻ human agent (trong 7 ngày). Nội dung tin nhắn: xem "
            "transcript_ref."
        ),
        draft_id=None,
        transcript_ref=transcript_ref(conversation_id, inbound_hwm),
    )
