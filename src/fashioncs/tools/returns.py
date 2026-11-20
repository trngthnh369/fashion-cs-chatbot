"""``create_return_request``: return eligibility for the caller's own order.

Owner decisions M3 (2026-11-20):

- only the verified account that placed the order may file a return; anyone else
  gets ``FORBIDDEN`` with the detail ``owner_only`` and is handed off to staff;
- a defect claim never makes an item eligible: the result is ``staff_review``
  with ``photos_required``, the bot hands off and staff decide.

Otherwise eligibility comes from the order subject's policy snapshot: the returns
revision in force on the Vietnam-local date of ``placed_at``, with the window start
named by that revision's ``window_start`` param. Cancelled and already returned
orders get fixed reason codes. Only an eligible request is written; an ineligible
answer carries the clause that decided it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Self

import structlog
from pydantic import Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.data.dataset import vn_date
from fashioncs.db.models import Order, OrderLine, ReturnRequest
from fashioncs.db.operations import (
    inbound_high_water_mark,
    lock_order_returns,
    requested_return_quantities,
    return_by_key,
)
from fashioncs.db.orders import get_order, order_lines
from fashioncs.domain.eligibility import ReturnDecision, return_eligibility
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import ParamValue, PolicyRevision
from fashioncs.tools.authz import owned_conversation, owned_order
from fashioncs.tools.base import (
    ErrorCode,
    ErrorDetail,
    Ok,
    Schema,
    ToolContext,
    ToolError,
    ToolKind,
    ok,
    tool,
)
from fashioncs.tools.fields import Code, OrderId

log = structlog.get_logger(__name__)

REQUEST_PREFIX = "RR-"
REQUEST_ID_CHARS = 12
MAX_ITEMS = 10
FIXED_REASONS = {"cancelled": "order_cancelled", "returned": "already_returned"}
# The items, with earlier requests for the order, exceed the quantity bought.
ALREADY_REQUESTED = "already_requested"
# A customer's defect claim: staff decide from photos, the bot never does.
DEFECT_CLAIM = "defect_claim"


class ReturnReason(StrEnum):
    DEFECT = "defect"
    WRONG_ITEM = "wrong_item"
    SIZE_FIT = "size_fit"
    CHANGED_MIND = "changed_mind"
    OTHER = "other"


class ReturnOutcome(StrEnum):
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    STAFF_REVIEW = "staff_review"


class ReturnItem(Schema):
    sku: Code
    qty: int = Field(ge=1, le=MAX_ITEMS)
    used: bool
    tags_attached: bool


class ReturnRequestInput(Schema):
    order_id: OrderId
    items: tuple[ReturnItem, ...] = Field(min_length=1, max_length=MAX_ITEMS)
    reason: ReturnReason

    @model_validator(mode="after")
    def _unique_items(self) -> Self:
        skus = [item.sku for item in self.items]
        if len(set(skus)) != len(skus):
            raise ValueError("each SKU appears once")
        return self


class ReturnRequestResult(Schema):
    outcome: ReturnOutcome
    snapshot_id: str
    request_id: str | None = None
    clause_id: str | None = None
    reason_code: str | None = None
    photos_required: bool = False


def return_idempotency_key(conversation_id: str, inp: ReturnRequestInput) -> str:
    content = {
        "conversation_id": conversation_id,
        "order_id": inp.order_id,
        "items": sorted((i.sku, i.qty, i.used, i.tags_attached) for i in inp.items),
        "reason": inp.reason.value,
    }
    raw = json.dumps(content, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _facts(
    order: Order,
    line: OrderLine,
    item: ReturnItem,
    reason: ReturnReason,
    revision: PolicyRevision,
    ctx: ToolContext,
) -> dict[str, ParamValue]:
    facts: dict[str, ParamValue] = {
        "delivered": order.delivered_at is not None,
        "sale_item": line.sale_item,
        "used": item.used,
        "tags_attached": item.tags_attached,
        # A claim never binds a defect (M3): defect requests stop before this.
        "has_defect": False,
        "wrong_item": reason is ReturnReason.WRONG_ITEM,
    }
    start_field = str(revision.params.get("window_start", "delivered_at"))
    if start_field not in ("delivered_at", "placed_at"):
        raise ToolError(ErrorCode.UNAVAILABLE, "policy window start is not supported")
    start = order.delivered_at if start_field == "delivered_at" else order.placed_at
    if start is not None:
        facts["days_since_window_start"] = (vn_date(ctx.now()) - vn_date(start)).days
    return facts


def _decide(
    order: Order,
    lines: list[OrderLine],
    inp: ReturnRequestInput,
    revision: PolicyRevision,
    ctx: ToolContext,
    requested: Mapping[str, int],
) -> ReturnDecision:
    """``requested`` is the quantity per SKU already in eligible requests."""
    fixed = FIXED_REASONS.get(order.status)
    if fixed is not None:
        return ReturnDecision(False, None, fixed)
    by_sku = {line.sku: line for line in lines}
    for item in inp.items:
        line = by_sku[item.sku]
        if item.qty + requested.get(item.sku, 0) > line.qty:
            return ReturnDecision(False, None, ALREADY_REQUESTED)
        decision = return_eligibility(
            revision, _facts(order, line, item, inp.reason, revision, ctx)
        )
        if decision.missing:
            # Authored data error: the names stay in the log, not in the reply.
            log.error("return_policy_unbound", conditions=list(decision.missing))
            raise ToolError(ErrorCode.UNAVAILABLE, "return policy is not available")
        if not decision.eligible:
            return decision
    return ReturnDecision(True, None, None)


def _check_items(lines: list[OrderLine], inp: ReturnRequestInput) -> None:
    by_sku = {line.sku: line for line in lines}
    for index, item in enumerate(inp.items):
        line = by_sku.get(item.sku)
        if line is None or item.qty > line.qty:
            raise ToolError(
                ErrorCode.INVALID_INPUT,
                "items must be lines of the order",
                details=[ErrorDetail(field=f"items[{index}]", issue="not_in_order")],
            )


@tool(
    "create_return_request",
    ToolKind.WRITE,
    ReturnRequestInput,
    ReturnRequestResult,
)
async def create_return_request(
    inp: ReturnRequestInput, ctx: ToolContext
) -> Ok[ReturnRequestResult]:
    key = return_idempotency_key(ctx.conversation_id, inp)
    # Replay first: a retried job gets the stored request back unchanged.
    async with ctx.sessions.begin() as session:
        await owned_conversation(session, ctx)
        existing = await return_by_key(session, key)
    if existing is not None:
        return ok(_from_row(existing), ctx, "return_requests:replay")
    owned = await owned_order(ctx, inp.order_id)
    async with ctx.sessions.begin() as session:
        await owned_conversation(session, ctx)
        existing = await return_by_key(session, key)
        if existing is not None:
            return ok(_from_row(existing), ctx, "return_requests:replay")
        if (
            await inbound_high_water_mark(session, ctx.conversation_id)
            != ctx.inbound_hwm
        ):
            raise ToolError(
                ErrorCode.CONFLICT,
                "the conversation moved on; recompute the request",
                details=[ErrorDetail(field="conversation", issue="superseded")],
            )
        result = await _decide_and_store(session, inp, ctx, owned.order_id, key)
    return ok(result, ctx, f"orders+policy:{result.snapshot_id}")


async def _decide_and_store(
    session: AsyncSession,
    inp: ReturnRequestInput,
    ctx: ToolContext,
    order_id: str,
    key: str,
) -> ReturnRequestResult:
    order = await get_order(session, order_id)
    if order is None:
        raise ToolError(ErrorCode.UNAVAILABLE, "order disappeared")
    lines = await order_lines(session, order_id)
    _check_items(lines, inp)
    subject = PolicyContext.for_order(ctx.knowledge, order_id, vn_date(order.placed_at))
    if inp.reason is ReturnReason.DEFECT:
        return ReturnRequestResult(
            outcome=ReturnOutcome.STAFF_REVIEW,
            snapshot_id=subject.snapshot_id,
            reason_code=DEFECT_CLAIM,
            photos_required=True,
        )
    revision = subject.snapshot.revision("returns")
    await lock_order_returns(session, order_id)
    requested = await requested_return_quantities(session, order_id)
    decision = _decide(order, lines, inp, revision, ctx, requested)
    result = ReturnRequestResult(
        outcome=(
            ReturnOutcome.ELIGIBLE if decision.eligible else ReturnOutcome.INELIGIBLE
        ),
        snapshot_id=subject.snapshot_id,
        clause_id=decision.clause_id,
        reason_code=decision.reason_code,
    )
    if not decision.eligible:
        return result
    result = result.model_copy(
        update={"request_id": REQUEST_PREFIX + key[:REQUEST_ID_CHARS].upper()}
    )
    session.add(
        ReturnRequest(
            request_id=result.request_id,
            conversation_id=ctx.conversation_id,
            idempotency_key=key,
            order_id=order_id,
            items=[i.model_dump() for i in inp.items],
            reason=inp.reason.value,
            eligible=True,
            snapshot_id=subject.snapshot_id,
            clause_id=None,
            reason_code=None,
            created_at=ctx.now(),
        )
    )
    return result


def _from_row(row: ReturnRequest) -> ReturnRequestResult:
    return ReturnRequestResult(
        outcome=ReturnOutcome.ELIGIBLE if row.eligible else ReturnOutcome.INELIGIBLE,
        snapshot_id=row.snapshot_id,
        request_id=row.request_id,
        clause_id=row.clause_id,
        reason_code=row.reason_code,
    )
