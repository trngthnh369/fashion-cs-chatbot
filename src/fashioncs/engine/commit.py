"""The commit protocol: a write happens only at an explicit, saved commit point.

1. The runner saves the state with a ``CommitIntent`` (the exact tool input, its
   content-derived idempotency key, the confirming turn's high-water mark).
2. ``execute`` calls the write tool with that mark; the tool checks the mark and
   the draft version inside its own transaction and is idempotent by key.
3. On success the follow-up handoff runs (idempotent by its own key), and only
   then does the runner save the state without the intent.

A crash anywhere before step 3 leaves the intent saved, and the next run resumes
it with the same input: an existing row is replayed, never duplicated; a write
that never happened meets the newer mark and aborts.

A ``handoff`` intent is a ticket with no draft behind it (the complaint flow): its
write is the handoff itself, it never aborts (the handoff tool has no commit-point
check) and it is never escalated, since escalating means another handoff. A final
refusal comes back ``rejected``; the runner then takes the chat without a ticket
and raises a ``handoff_failed`` alert, so the customer is never left silent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

import structlog

from fashioncs.engine.drafts import CommitRequest
from fashioncs.engine.gateway import WriteGateway
from fashioncs.engine.render import Segment
from fashioncs.engine.state import CommitIntent
from fashioncs.engine.write_claims import (
    ComplaintHandedOff,
    DraftAck,
    ReturnAck,
    ReturnIneligible,
    ReturnOwnerOnly,
    ReturnStaffReview,
    StaffWillHelp,
)
from fashioncs.engine.write_gate import WriteHeld
from fashioncs.tools.authz import OWNER_ONLY_ISSUE
from fashioncs.tools.base import Err, ErrorCode, Ok
from fashioncs.tools.draft_order import DraftOrderInput, draft_idempotency_key
from fashioncs.tools.handoff import HandoffInput, HandoffReason, Priority, handoff_key
from fashioncs.tools.returns import (
    ReturnOutcome,
    ReturnRequestInput,
    return_idempotency_key,
)

log = structlog.get_logger(__name__)

PLACEHOLDER_KEY = "0" * 64
SUPERSEDED = "superseded"
# Outcomes that may succeed on a later try; anything else is final.
TRANSIENT = frozenset(
    {ErrorCode.UNAVAILABLE, ErrorCode.TIMEOUT, ErrorCode.RATE_LIMITED}
)


def build_intent(
    request: CommitRequest, conversation_id: str, inbound_hwm: int, inbound_seq: int
) -> CommitIntent:
    """The exact tool input, validated by the tool's own schema, with its key."""
    if request.kind == "handoff":
        ticket = HandoffInput.model_validate(
            {
                **request.payload,
                "transcript_ref": transcript_ref(conversation_id, inbound_hwm),
            }
        )
        key = handoff_key(conversation_id, ticket)
        payload = ticket.model_dump(mode="json")
    elif request.kind == "draft_order":
        draft = DraftOrderInput.model_validate(
            {**request.payload, "idempotency_key": PLACEHOLDER_KEY}
        )
        key = draft_idempotency_key(conversation_id, draft)
        payload = draft.model_copy(update={"idempotency_key": key}).model_dump(
            mode="json"
        )
    elif request.kind == "return_request":
        ret = ReturnRequestInput.model_validate(request.payload)
        key = return_idempotency_key(conversation_id, ret)
        payload = ret.model_dump(mode="json")
    else:
        assert_never(request.kind)
    return CommitIntent(
        kind=request.kind,
        payload=payload,
        key=key,
        version=request.version,
        inbound_hwm=inbound_hwm,
        inbound_seq=inbound_seq,
    )


Status = Literal["done", "aborted", "failed", "rejected", "held"]


@dataclass(frozen=True, slots=True)
class CommitResult:
    """``done``: written (and handed off); ``aborted``: nothing written, the draft
    must be confirmed again; ``failed``: unknown, the intent stays for a resume;
    ``rejected``: the tool refused for good (the runner hands it to staff);
    ``held``: the write gate kept the tool from running (kill switch or breaker),
    the intent stays as it is and counts no attempt.
    ``handed_off``: a ticket was opened, so staff now own the conversation."""

    status: Status
    segments: tuple[Segment, ...] = ()
    reason: str | None = None
    handed_off: bool = False


def transcript_ref(conversation_id: str, inbound_hwm: int) -> str:
    """Where staff read the messages: a pointer, never the text itself."""
    return f"conversation:{conversation_id}@{inbound_hwm}"


def _transcript(conversation_id: str, intent: CommitIntent) -> str:
    return transcript_ref(conversation_id, intent.inbound_hwm)


async def _handoff(
    writes: WriteGateway,
    conversation_id: str,
    intent: CommitIntent,
    reason: HandoffReason,
    summary: str,
    draft_id: str | None = None,
) -> bool:
    result = await writes.handoff_to_staff(
        HandoffInput(
            reason_code=reason,
            priority=Priority.NORMAL,
            summary=summary,
            draft_id=draft_id,
            transcript_ref=_transcript(conversation_id, intent),
        )
    )
    if not isinstance(result, Ok):
        log.warning("handoff_failed", code=result.code.value, reason=reason.value)
    return isinstance(result, Ok)


async def escalate(
    writes: WriteGateway, conversation_id: str, intent: CommitIntent, why: str
) -> CommitResult:
    """Hand the request to staff instead of retrying; ``failed`` if even that fails."""
    if intent.kind == "handoff":
        # The write was the handoff: another one would fail the same way, so
        # the runner falls back to a takeover without a ticket.
        return CommitResult("rejected", reason=why or "handoff")
    summary = (
        "Đơn nháp chưa ghi được, cần nhân viên hỗ trợ khách."
        if intent.kind == "draft_order"
        else "Yêu cầu đổi trả chưa ghi được, cần nhân viên hỗ trợ khách."
    )
    if await _handoff(writes, conversation_id, intent, HandoffReason.OTHER, summary):
        log.info("commit_escalated", kind=intent.kind, why=why)
        return CommitResult("done", (StaffWillHelp(),), reason=why, handed_off=True)
    return CommitResult("failed", reason="handoff")


def _refused(err: Err) -> CommitResult:
    """A write error: retry later only when it may pass; a final one is ``rejected``."""
    if err.code is ErrorCode.CONFLICT:
        return _aborted(err)
    if err.code in TRANSIENT:
        return CommitResult("failed", reason=err.code.value)
    return CommitResult("rejected", reason=err.code.value)


def _aborted(err: Err) -> CommitResult:
    superseded = any(d.issue == SUPERSEDED for d in err.details)
    return CommitResult("aborted", reason=SUPERSEDED if superseded else "changed")


async def _draft(
    writes: WriteGateway, conversation_id: str, intent: CommitIntent
) -> CommitResult:
    made = await writes.create_draft_order(
        DraftOrderInput.model_validate(intent.payload)
    )
    if isinstance(made, Err):
        return _refused(made)
    draft_id = made.data.draft_id
    summary = f"Đơn nháp {draft_id} chờ nhân viên xác nhận với khách."
    if not await _handoff(
        writes, conversation_id, intent, HandoffReason.DRAFT_ORDER, summary, draft_id
    ):
        return CommitResult("failed", reason="handoff")
    return CommitResult("done", (DraftAck(draft_id),), handed_off=True)


async def _return(
    writes: WriteGateway, conversation_id: str, intent: CommitIntent
) -> CommitResult:
    made = await writes.create_return_request(
        ReturnRequestInput.model_validate(intent.payload)
    )
    if isinstance(made, Err):
        if made.code is ErrorCode.FORBIDDEN and any(
            d.issue == OWNER_ONLY_ISSUE for d in made.details
        ):
            return CommitResult("done", (ReturnOwnerOnly(),))
        return _refused(made)
    result = made.data
    if result.outcome is ReturnOutcome.INELIGIBLE:
        return CommitResult(
            "done", (ReturnIneligible(result.clause_id, result.reason_code),)
        )
    if result.outcome is ReturnOutcome.STAFF_REVIEW:
        summary = "Khách báo sản phẩm lỗi, cần xem ảnh để quyết định đổi trả."
        if not await _handoff(
            writes, conversation_id, intent, HandoffReason.DEFECT_CLAIM, summary
        ):
            return CommitResult("failed", reason="handoff")
        return CommitResult("done", (ReturnStaffReview(),), handed_off=True)
    request_id = result.request_id or ""
    summary = f"Yêu cầu đổi trả {request_id} đủ điều kiện, cần hướng dẫn gửi hàng."
    if not await _handoff(
        writes, conversation_id, intent, HandoffReason.RETURN_REQUEST, summary
    ):
        return CommitResult("failed", reason="handoff")
    return CommitResult("done", (ReturnAck(request_id),), handed_off=True)


async def _ticket(writes: WriteGateway, intent: CommitIntent) -> CommitResult:
    """The handoff is the write: idempotent by its key, never aborted."""
    ticket = HandoffInput.model_validate(intent.payload)
    made = await writes.handoff_to_staff(ticket)
    if isinstance(made, Err):
        if made.code in TRANSIENT:
            return CommitResult("failed", reason=made.code.value)
        return CommitResult("rejected", reason=made.code.value)
    ack: Segment = (
        ComplaintHandedOff()
        if ticket.reason_code is HandoffReason.COMPLAINT
        else StaffWillHelp()
    )
    return CommitResult("done", (ack,), handed_off=True)


async def execute(
    writes: WriteGateway, conversation_id: str, intent: CommitIntent
) -> CommitResult:
    """Make the saved write (idempotent), then its handoff."""
    try:
        if intent.kind == "handoff":
            result = await _ticket(writes, intent)
        elif intent.kind == "draft_order":
            result = await _draft(writes, conversation_id, intent)
        elif intent.kind == "return_request":
            result = await _return(writes, conversation_id, intent)
        else:
            assert_never(intent.kind)
    except WriteHeld as held:
        log.info("commit", kind=intent.kind, status="held", reason=held.by)
        return CommitResult("held", reason=held.by)
    log.info("commit", kind=intent.kind, status=result.status, reason=result.reason)
    if result.status == "rejected":
        return await escalate(writes, conversation_id, intent, result.reason or "")
    return result
