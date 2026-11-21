"""``handoff_to_staff``: open a ticket and put the conversation in takeover.

Never blocked by newer customer messages (no commit-point check): a handoff is the
safe outcome, and later messages are attached to its ticket (Phase 6). A new
ticket raises one ``handoff_opened`` staff alert with its priority, in the same
transaction; a replay raises none.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum

from pydantic import Field

from fashioncs.db.models import HandoffTicket
from fashioncs.db.operations import (
    get_draft,
    handoff_alert,
    set_takeover,
    ticket_by_key,
)
from fashioncs.tools.authz import owned_conversation
from fashioncs.tools.base import (
    ErrorCode,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ok,
    tool,
)

TICKET_PREFIX = "TK-"
TICKET_ID_CHARS = 12
OPEN = "open"


class HandoffReason(StrEnum):
    CUSTOMER_REQUEST = "customer_request"
    DRAFT_ORDER = "draft_order"
    RETURN_REQUEST = "return_request"
    DEFECT_CLAIM = "defect_claim"  # staff decide from photos (owner decision M3)
    COMPLAINT = "complaint"
    VIP = "vip"
    POLICY_EXCEPTION = "policy_exception"
    VERIFICATION_FAILED = "verification_failed"
    LOW_CONFIDENCE = "low_confidence"
    OUT_OF_SCOPE = "out_of_scope"
    OTHER = "other"


class Priority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class HandoffInput(Schema):
    reason_code: HandoffReason
    priority: Priority
    summary: str = Field(min_length=1, max_length=1000)
    draft_id: str | None = Field(default=None, pattern=r"^DR-[0-9A-F]{12}$")
    transcript_ref: str = Field(min_length=1, max_length=128)


class HandoffResult(Schema):
    ticket_id: str
    takeover: bool


def handoff_key(conversation_id: str, inp: HandoffInput) -> str:
    content = [conversation_id, inp.reason_code.value, inp.draft_id, inp.transcript_ref]
    raw = json.dumps(content)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@tool("handoff_to_staff", ToolKind.WRITE, HandoffInput, HandoffResult)
async def handoff_to_staff(inp: HandoffInput, ctx: ToolContext) -> Ok[HandoffResult]:
    key = handoff_key(ctx.conversation_id, inp)
    now = ctx.now()
    async with ctx.sessions.begin() as session:
        await owned_conversation(session, ctx)
        existing = await ticket_by_key(session, key)
        if existing is not None:
            result = HandoffResult(ticket_id=existing.ticket_id, takeover=True)
            return ok(result, ctx, "handoff_tickets:replay")
        if inp.draft_id is not None:
            draft = await get_draft(session, inp.draft_id)
            if draft is None or draft.conversation_id != ctx.conversation_id:
                raise ToolError(ErrorCode.INVALID_INPUT, "draft_id: not in this chat")
        ticket_id = TICKET_PREFIX + key[:TICKET_ID_CHARS].upper()
        session.add(
            HandoffTicket(
                ticket_id=ticket_id,
                conversation_id=ctx.conversation_id,
                idempotency_key=key,
                reason=inp.reason_code.value,
                priority=inp.priority.value,
                summary=inp.summary,
                draft_id=inp.draft_id,
                transcript_ref=inp.transcript_ref,
                status=OPEN,
                created_at=now,
            )
        )
        await set_takeover(session, ctx.conversation_id, now)
        handoff_alert(session, ticket_id, ctx.conversation_id, inp.priority.value, now)
    return ok(HandoffResult(ticket_id=ticket_id, takeover=True), ctx, "handoff_tickets")
