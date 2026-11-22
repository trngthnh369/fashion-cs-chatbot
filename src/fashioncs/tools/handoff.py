"""``handoff_to_staff``: open a ticket and put the conversation in takeover.

Never blocked by newer customer messages (no commit-point check): a handoff is the
safe outcome, and later messages are attached to its ticket (Phase 6). A new
ticket raises one ``handoff_opened`` staff alert with its priority, in the same
transaction and under the per-page alert cap; a replay raises none.

Complaints across identities: a complaint ticket on a page that already had
``complaint_page_limit`` of them in the window is still opened, with its
takeover and its priority, but its alert collapses into the page's cap marker,
so a flood of complaints cannot flood staff with alerts.
"""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from enum import StrEnum

from pydantic import Field

from fashioncs.db.guards import page_tickets_since
from fashioncs.db.models import HandoffTicket
from fashioncs.db.operations import (
    AlertKind,
    NewAlert,
    add_alert,
    get_draft,
    lock_page_alerts,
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
    OUTSIDE_WINDOW = "outside_window"  # the bot may no longer answer
    COST_CAP = "cost_cap"  # the conversation budget is spent (row 18)
    MODEL_REFUSED = "model_refused"  # the model declined the message (row 15)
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
        collapse = False
        if inp.reason_code is HandoffReason.COMPLAINT:
            window = timedelta(minutes=ctx.limits.complaint_page_window_minutes)
            page = ctx.caller.page_id
            # The page lock before the count (the row lock is already held), so
            # concurrent complaints on one page see each other's tickets.
            await lock_page_alerts(session, page)
            recent = await page_tickets_since(
                session, page, HandoffReason.COMPLAINT.value, now - window
            )
            collapse = recent >= ctx.limits.complaint_page_limit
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
        await set_takeover(session, ctx.conversation_id, now, ctx.inbound_hwm)
        alert = NewAlert(
            AlertKind.HANDOFF_OPENED,
            ticket_id,
            ctx.conversation_id,
            ctx.caller.page_id,
            priority=inp.priority.value,
            ticket_id=ticket_id,
        )
        await add_alert(session, alert, now, ctx.limits.alert_cap(), collapse=collapse)
    return ok(HandoffResult(ticket_id=ticket_id, takeover=True), ctx, "handoff_tickets")
