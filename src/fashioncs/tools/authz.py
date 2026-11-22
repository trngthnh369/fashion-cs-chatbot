"""Tool-level authorization against the verified caller.

Order access: the verified owner of an order (by account) always has access.
Anyone else must give the last four digits of the order's recipient phone (order
status only; returns are owner-only). Every such check is recorded in its own
committed transaction, serialised per requester and per order id (owner decision
M4, 2026-11-20, and its follow-up the same day):

- a requester gets a bounded number of checks per window and of failures per
  failure window; past either, it gets ``RATE_LIMITED``;
- a page has a failure budget across every requester and order (the shared
  guessing budget, 2026-11-21); once it is spent, every non-owner check on that
  page gets ``RATE_LIMITED`` for the rest of the window and staff get one page
  alert, so guesses spread over many accounts and orders still meet a limit;
- an order has a failure budget across all requesters; once it is spent, phone
  verification for that order is suspended for the rest of the window and every
  requester, the real owner included, gets ``FORBIDDEN`` with ``staff_handoff``
  (staff verify by other means), so guessing gains nothing and the owner is
  routed, never locked out; the account owner keeps direct access;
- repeated failures raise a staff alert about the requester (once per window)
  and about the order (at the threshold, then at each doubling);
- an unknown order id and wrong digits return the same ``FORBIDDEN`` message, so
  the response never reveals existence (unknown ids have a budget too).
"""

from __future__ import annotations

import hmac
import re
from datetime import timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.customers import customer_for_caller
from fashioncs.db.models import Conversation, Customer, Order
from fashioncs.db.operations import (
    AlertKind,
    LookupOutcome,
    NewAlert,
    add_alert,
    alert_raised_since,
    caller_failures_since,
    caller_lookups_since,
    conversation_for_update,
    lock_caller_lookups,
    lock_order_lookups,
    lock_page_lookups,
    order_failures_since,
    page_failures_since,
    record_lookup,
)
from fashioncs.db.orders import get_order
from fashioncs.tools.base import ErrorCode, ErrorDetail, ToolContext, ToolError
from fashioncs.tools.fields import ORDER_ID_PATTERN

ORDER_ID = re.compile(ORDER_ID_PATTERN)
PHONE_TAIL = 4
NO_ORDER_TAIL = b"----"  # compared like a real tail, so timing does not differ

VERIFY_REQUIRED = "order verification required"
VERIFY_FAILED = "order verification failed"
OWNER_ONLY = "only the account that placed the order can do this; staff can help"
NOT_YOUR_CONVERSATION = "conversation not accessible"
TOO_MANY_CHECKS = "too many order checks, try later"
OWNER_ONLY_ISSUE = "owner_only"
STAFF_NOTIFIED = "staff_notified"
VERIFY_SUSPENDED = "order verification is handled by staff for this order"
STAFF_HANDOFF = "staff_handoff"


async def caller_customer(session: AsyncSession, ctx: ToolContext) -> Customer | None:
    return await customer_for_caller(session, ctx.caller, ctx.app_mode)


async def owned_conversation(session: AsyncSession, ctx: ToolContext) -> Conversation:
    """Lock and return the turn's conversation if it belongs to the verified caller."""
    conversation = await conversation_for_update(session, ctx.conversation_id)
    caller = ctx.caller
    if conversation is None or (
        conversation.channel,
        conversation.page_id,
        conversation.channel_user_id,
    ) != (caller.channel, caller.page_id, caller.channel_user_id):
        raise ToolError(ErrorCode.FORBIDDEN, NOT_YOUR_CONVERSATION)
    return conversation


async def _order_and_owner(
    ctx: ToolContext, order_id: str
) -> tuple[Order | None, bool]:
    if not ORDER_ID.match(order_id):
        raise ToolError(ErrorCode.INVALID_INPUT, "order id format is LS-#####")
    async with ctx.sessions() as session:
        order = await get_order(session, order_id)
        customer = await caller_customer(session, ctx)
    owned = (
        order is not None
        and customer is not None
        and order.customer_id == customer.customer_id
    )
    return order, owned


async def owned_order(ctx: ToolContext, order_id: str) -> Order:
    """The order, only if the verified caller placed it (owner decision M3).

    A stranger and an unknown id get the same ``FORBIDDEN`` with the detail
    ``owner_only``, so the engine hands off to staff without learning anything.
    """
    order, owned = await _order_and_owner(ctx, order_id)
    if order is None or not owned:
        raise ToolError(
            ErrorCode.FORBIDDEN,
            OWNER_ONLY,
            details=[ErrorDetail(field="order_id", issue=OWNER_ONLY_ISSUE)],
        )
    return order


async def authorized_order(
    ctx: ToolContext, order_id: str, phone_last4: str | None
) -> Order:
    """The order, if the caller owns it or proves knowledge of the phone tail."""
    order, owned = await _order_and_owner(ctx, order_id)
    if order is not None and owned:
        return order
    if phone_last4 is None:
        raise ToolError(ErrorCode.FORBIDDEN, VERIFY_REQUIRED)
    return await _check_phone_tail(ctx, order_id, order, phone_last4)


async def _check_phone_tail(
    ctx: ToolContext, order_id: str, order: Order | None, phone_last4: str
) -> Order:
    limits = ctx.limits
    now = ctx.now()
    caller_key = ctx.caller.key()
    page_id = ctx.caller.page_id
    failure_since = now - timedelta(hours=limits.lookup_failure_window_hours)
    notified = False
    # Committed even when the check fails: the failure must count. Locks are taken
    # page, then caller, then order, always in that order: the page lock keeps the
    # shared budget exact, the caller lock stops parallel calls from overshooting
    # the requester's limits, the order lock keeps the per-order alert count exact.
    async with ctx.sessions.begin() as session:
        await lock_page_lookups(session, page_id)
        await lock_caller_lookups(session, caller_key)
        await lock_order_lookups(session, order_id)
        page_failures = await page_failures_since(session, page_id, failure_since)
        if page_failures >= limits.lookup_page_failure_budget:
            raise ToolError(ErrorCode.RATE_LIMITED, TOO_MANY_CHECKS)
        recent = await caller_lookups_since(
            session,
            caller_key,
            now - timedelta(minutes=limits.lookup_caller_window_minutes),
        )
        caller_failures = await caller_failures_since(
            session, caller_key, failure_since
        )
        if (
            recent >= limits.lookup_caller_limit
            or caller_failures >= limits.lookup_max_failures
        ):
            raise ToolError(ErrorCode.RATE_LIMITED, TOO_MANY_CHECKS)
        order_failures = await order_failures_since(session, order_id, failure_since)
        if order_failures >= limits.lookup_order_failure_budget:
            # The digits are not even compared: a guess can no longer succeed.
            raise ToolError(
                ErrorCode.FORBIDDEN,
                VERIFY_SUSPENDED,
                details=[ErrorDetail(field="order_id", issue=STAFF_HANDOFF)],
            )
        tail = (
            order.recipient_phone[-PHONE_TAIL:].encode("utf-8")
            if order is not None
            else NO_ORDER_TAIL
        )
        # UTF-8, not ASCII: a stored non-ASCII phone must count as a failure, not
        # raise and roll the attempt back.
        matches = hmac.compare_digest(tail, phone_last4.encode("utf-8"))
        verified = order is not None and matches
        outcome = LookupOutcome.OK if verified else LookupOutcome.WRONG
        if not verified:
            requester_failures = caller_failures + 1
            if requester_failures >= limits.lookup_alert_failures:
                notified = await _alert_once(
                    session,
                    ctx,
                    AlertKind.REQUESTER_FAILURES,
                    caller_key,
                    requester_failures,
                )
            # Never reported to the caller: unknown ids count like real ones, but
            # staff, not the caller, should see which order is being probed.
            if escalation_step(order_failures + 1, limits.lookup_order_alert_failures):
                await _alert_once(
                    session,
                    ctx,
                    AlertKind.ORDER_FAILURES,
                    order_id,
                    order_failures + 1,
                    exact=True,
                )
        if not verified and page_failures + 1 >= limits.lookup_page_failure_budget:
            await _alert_once(
                session, ctx, AlertKind.PAGE_FAILURES, page_id, page_failures + 1
            )
        await record_lookup(session, order_id, caller_key, page_id, outcome, now)
    if not verified or order is None:
        details = (
            [ErrorDetail(field="phone_last4", issue=STAFF_NOTIFIED)] if notified else []
        )
        raise ToolError(ErrorCode.FORBIDDEN, VERIFY_FAILED, details=details)
    return order


def escalation_step(failures: int, threshold: int) -> bool:
    """True at ``threshold`` and at each doubling of it (5, 10, 20, 40, ...)."""
    if failures < threshold or failures % threshold:
        return False
    steps = failures // threshold
    return steps & (steps - 1) == 0


async def _alert_once(
    session: AsyncSession,
    ctx: ToolContext,
    kind: AlertKind,
    subject: str,
    failures: int,
    *,
    exact: bool = False,
) -> bool:
    """Raise ``kind`` about ``subject`` once per window (``exact``: once per count).

    Counts are read under the advisory locks, so each count is reached once.
    """
    now = ctx.now()
    since = now - timedelta(hours=ctx.limits.lookup_failure_window_hours)
    at_count = failures if exact else None
    if await alert_raised_since(session, kind, subject, since, at_count):
        return False
    alert = NewAlert(kind, subject, ctx.conversation_id, ctx.caller.page_id, failures)
    # Capped counts as notified: the page's cap marker told staff.
    await add_alert(session, alert, now, ctx.limits.alert_cap())
    return True
