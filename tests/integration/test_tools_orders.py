"""Customer and order tools: authorization by verified caller, phone check,
per-requester limits, a per-order failure budget that routes to staff, staff
alerts, and owner-only return eligibility from the order's policy snapshot.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.data import spec
from fashioncs.data.dataset import Dataset
from fashioncs.db.customers import customer_for_caller
from fashioncs.db.engine import create_session_factory
from fashioncs.db.models import OrderLookupAttempt, ReturnRequest, StaffAlert
from fashioncs.db.operations import AlertKind, LookupOutcome
from fashioncs.tools import REGISTRY
from fashioncs.tools.base import Err, ErrorCode, Ok, ToolResult, VerifiedCaller
from fashioncs.tools.customer import GetCustomerInput, get_customer
from fashioncs.tools.order_status import OrderStatusInput, get_order_status
from fashioncs.tools.returns import (
    ReturnItem,
    ReturnOutcome,
    ReturnReason,
    ReturnRequestInput,
    create_return_request,
)
from tool_support import FIXTURE_PSID, WORLD_NOW, ContextFactory, add_conversation

pytestmark = pytest.mark.integration

STRANGER = "1111111111111111"
OTHER_STRANGER = "2222222222222222"
OWNER_TAIL = "8670"  # recipient phone tail of C00007's orders
REVISION_CLOCK = spec.vn_datetime(spec.FIXTURE_REVISION_CLOCK, spec.HISTORY_CUTOFF_TIME)


def _ok[T: Any](result: ToolResult[T]) -> T:
    assert isinstance(result, Ok), result
    return result.data


def _err(result: ToolResult[Any]) -> Err:
    assert isinstance(result, Err), result
    return result


def _status(order_id: str, phone_last4: str | None = None) -> OrderStatusInput:
    return OrderStatusInput(order_id=order_id, phone_last4=phone_last4)


# --- get_customer -------------------------------------------------------------------


async def test_customer_comes_from_the_verified_caller_masked(
    make_ctx: ContextFactory,
) -> None:
    info = _ok(await get_customer(GetCustomerInput(), make_ctx()))

    assert info.customer_id == "C00007"
    assert info.masked_phone.startswith("***")
    assert OWNER_TAIL not in info.masked_phone[:-3]


async def test_an_unknown_caller_has_no_customer(make_ctx: ContextFactory) -> None:
    result = await get_customer(GetCustomerInput(), make_ctx(psid=STRANGER))

    assert _err(result).code is ErrorCode.NOT_FOUND


async def test_a_typed_phone_number_cannot_select_a_customer(
    make_ctx: ContextFactory, dataset: Dataset
) -> None:
    phone = dataset.tables["customers"][0]["phone"]

    result = await REGISTRY["get_customer"].call_raw(
        {"phone": phone}, make_ctx(psid=STRANGER)
    )

    assert _err(result).code is ErrorCode.INVALID_INPUT


# --- get_order_status ---------------------------------------------------------------


async def test_the_owner_sees_status_and_timeline(make_ctx: ContextFactory) -> None:
    info = _ok(await get_order_status(_status("ls-90003"), make_ctx()))

    assert info.status == "shipped"
    assert next(e.event for e in info.timeline) == "placed"
    assert info.tracking_code


async def test_a_stranger_needs_the_phone_tail(make_ctx: ContextFactory) -> None:
    missing = await get_order_status(_status("LS-90003"), make_ctx(psid=STRANGER))
    right = await get_order_status(
        _status("LS-90003", OWNER_TAIL), make_ctx(psid=STRANGER)
    )

    assert _err(missing).message == "order verification required"
    assert _ok(right).status == "shipped"


async def _alerts(engine: AsyncEngine) -> list[tuple[str, str, int]]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            select(StaffAlert.kind, StaffAlert.subject, StaffAlert.failures).order_by(
                StaffAlert.alert_id
            )
        )
        return [tuple(row) for row in rows]


async def _wrong_guesses(
    make_ctx: ContextFactory, psid: str, count: int, order_id: str = "LS-90003"
) -> list[Err]:
    ctx = make_ctx(psid=psid)
    return [
        _err(await get_order_status(_status(order_id, "0000"), ctx))
        for _ in range(count)
    ]


async def test_unknown_and_wrong_look_the_same(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(psid=STRANGER)
    other = make_ctx(psid=OTHER_STRANGER)

    unknown = _err(await get_order_status(_status("LS-99999", "0000"), ctx))
    wrong = _err(await get_order_status(_status("LS-90003", "0000"), ctx))
    unknown_no_tail = _err(await get_order_status(_status("LS-99999"), other))
    real_no_tail = _err(await get_order_status(_status("LS-90003"), other))

    assert unknown == wrong
    assert unknown.code is ErrorCode.FORBIDDEN
    assert "shipped" not in unknown.message
    assert unknown_no_tail == real_no_tail


async def test_failures_below_the_order_budget_leave_verification_open(
    make_ctx: ContextFactory,
) -> None:
    for n in range(4):
        await _wrong_guesses(make_ctx, f"9{n:015d}", 1)

    stranger = await get_order_status(
        _status("LS-90003", OWNER_TAIL), make_ctx(psid=STRANGER)
    )

    assert _ok(stranger).status == "shipped"


async def test_a_spent_order_budget_sends_every_requester_to_staff(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    for n in range(5):  # distributed guessing: one failure per identity
        await _wrong_guesses(make_ctx, f"9{n:015d}", 1)

    # The real owner on an unlinked identity, with the right digits.
    right_digits = _err(
        await get_order_status(_status("LS-90003", OWNER_TAIL), make_ctx(psid=STRANGER))
    )
    wrong_digits = _err(
        await get_order_status(
            _status("LS-90003", "0000"), make_ctx(psid=OTHER_STRANGER)
        )
    )
    account_owner = await get_order_status(_status("LS-90003"), make_ctx())
    later = WORLD_NOW + timedelta(hours=24, minutes=1)
    reopened = await get_order_status(
        _status("LS-90003", OWNER_TAIL), make_ctx(psid=STRANGER, now=later)
    )

    assert right_digits == wrong_digits  # guessing gains nothing
    assert right_digits.code is ErrorCode.FORBIDDEN
    assert [d.issue for d in right_digits.details] == ["staff_handoff"]
    assert _ok(account_owner).status == "shipped"  # never locked out
    assert _ok(reopened).status == "shipped"
    async with seeded_engine.connect() as conn:
        failures = await conn.scalar(
            select(func.count(OrderLookupAttempt.attempt_id)).where(
                OrderLookupAttempt.outcome == LookupOutcome.WRONG.value
            )
        )
    assert failures == 5  # suspended attempts are not recorded as guesses


async def test_an_unknown_order_id_has_the_same_budget(
    make_ctx: ContextFactory,
) -> None:
    for n in range(5):
        await _wrong_guesses(make_ctx, f"9{n:015d}", 1, order_id="LS-99999")

    unknown = _err(
        await get_order_status(_status("LS-99999", "1234"), make_ctx(psid=STRANGER))
    )

    assert [d.issue for d in unknown.details] == ["staff_handoff"]


async def test_a_requester_is_refused_after_five_failures_until_they_age_out(
    make_ctx: ContextFactory,
) -> None:
    # Spread over unknown ids, so only the requester limit, not an order budget,
    # is reached.
    ctx = make_ctx(psid=STRANGER)
    for n in range(5):
        await get_order_status(_status(f"LS-9999{n}", "0000"), ctx)

    refused = await get_order_status(
        _status("LS-90003", OWNER_TAIL), make_ctx(psid=STRANGER)
    )
    other = await get_order_status(
        _status("LS-90003", OWNER_TAIL), make_ctx(psid=OTHER_STRANGER)
    )
    later = WORLD_NOW + timedelta(hours=24, minutes=1)
    after_window = await get_order_status(
        _status("LS-90003", OWNER_TAIL), make_ctx(psid=STRANGER, now=later)
    )

    err = _err(refused)
    assert (err.code, err.retryable) == (ErrorCode.RATE_LIMITED, True)
    assert _ok(other).status == "shipped"  # only the requester is limited
    assert _ok(after_window).status == "shipped"


async def test_repeated_failures_alert_staff_once_per_requester(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    errors = await _wrong_guesses(make_ctx, STRANGER, 4, order_id="LS-99999")

    notified = [any(d.issue == "staff_notified" for d in e.details) for e in errors]
    assert notified == [False, False, True, False]
    caller_key = make_ctx(psid=STRANGER).caller.key()
    assert await _alerts(seeded_engine) == [
        (AlertKind.REQUESTER_FAILURES.value, caller_key, 3)
    ]


async def test_failures_on_one_order_alert_staff_about_the_order_silently(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    errors = [(await _wrong_guesses(make_ctx, f"9{n:015d}", 1))[0] for n in range(5)]

    assert not any(e.details for e in errors)
    assert len({(e.code, e.message) for e in errors}) == 1
    assert await _alerts(seeded_engine) == [
        (AlertKind.ORDER_FAILURES.value, "LS-90003", 5)
    ]


async def _seed_failures(engine: AsyncEngine, caller_key: str, count: int) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            insert(OrderLookupAttempt),
            [
                {
                    "order_id": "LS-99999",
                    "caller_key": caller_key,
                    "outcome": LookupOutcome.WRONG.value,
                    "at": WORLD_NOW - timedelta(hours=2),
                }
                for _ in range(count)
            ],
        )


async def test_concurrent_guesses_never_pass_the_fifth_failure(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    # Four failures already; wrong and right guesses race for the caller lock.
    ctx = make_ctx(psid=STRANGER, timeout_s=30)
    await _seed_failures(seeded_engine, ctx.caller.key(), 4)
    tails = ["0000" if n % 2 == 0 else OWNER_TAIL for n in range(8)]

    results = await asyncio.gather(
        *(get_order_status(_status("LS-90003", tail), ctx) for tail in tails)
    )

    async with seeded_engine.connect() as conn:
        outcomes = list(
            await conn.scalars(
                select(OrderLookupAttempt.outcome)
                .where(OrderLookupAttempt.at == WORLD_NOW)
                .order_by(OrderLookupAttempt.attempt_id)
            )
        )
    # Rows are written under the caller lock: nothing follows the fifth failure.
    assert outcomes.count(LookupOutcome.WRONG.value) == 1
    assert outcomes[-1] == LookupOutcome.WRONG.value
    succeeded = sum(isinstance(r, Ok) for r in results)
    assert succeeded == outcomes.count(LookupOutcome.OK.value)
    limited = [
        r for r in results if isinstance(r, Err) and r.code is ErrorCode.RATE_LIMITED
    ]
    assert len(limited) == len(tails) - len(outcomes)


async def test_concurrent_checks_respect_the_caller_rate_limit(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    ctx = make_ctx(psid=STRANGER, timeout_s=30)

    results = await asyncio.gather(
        *(get_order_status(_status("LS-90003", OWNER_TAIL), ctx) for _ in range(16))
    )

    limited = [
        r for r in results if isinstance(r, Err) and r.code is ErrorCode.RATE_LIMITED
    ]
    assert len(limited) == 6
    async with seeded_engine.connect() as conn:
        assert (
            await conn.scalar(select(func.count(OrderLookupAttempt.attempt_id))) == 10
        )


async def test_one_caller_is_rate_limited(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(psid=STRANGER)
    for _ in range(10):
        await get_order_status(_status("LS-90003", OWNER_TAIL), ctx)

    result = await get_order_status(_status("LS-90003", OWNER_TAIL), ctx)

    err = _err(result)
    assert (err.code, err.retryable) == (ErrorCode.RATE_LIMITED, True)


async def test_a_malformed_order_id_records_nothing(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    result = await REGISTRY["get_order_status"].call_raw(
        {"order_id": "DROP TABLE", "phone_last4": "0000"}, make_ctx(psid=STRANGER)
    )

    assert _err(result).code is ErrorCode.INVALID_INPUT
    async with seeded_engine.connect() as conn:
        assert await conn.scalar(select(func.count(OrderLookupAttempt.attempt_id))) == 0


async def test_the_trace_never_holds_the_phone_tail(make_ctx: ContextFactory) -> None:
    ctx = make_ctx(psid=STRANGER)

    await get_order_status(_status("LS-90003", OWNER_TAIL), ctx)

    assert OWNER_TAIL not in repr(ctx.trace)


# --- create_return_request ----------------------------------------------------------


def _return(
    order_id: str,
    sku: str,
    *,
    reason: ReturnReason = ReturnReason.SIZE_FIT,
    used: bool = False,
) -> ReturnRequestInput:
    return ReturnRequestInput(
        order_id=order_id,
        items=(ReturnItem(sku=sku, qty=1, used=used, tags_attached=True),),
        reason=reason,
    )


def _line_sku(dataset: Dataset, order_id: str) -> str:
    return next(
        line["sku"]
        for line in dataset.tables["order_lines"]
        if line["order_id"] == order_id
    )


async def _returns_count(engine: AsyncEngine) -> int:
    async with engine.connect() as conn:
        return int(await conn.scalar(select(func.count(ReturnRequest.request_id))) or 0)


@pytest.mark.parametrize(
    ("order_id", "now", "clause", "reason"),
    [
        ("LS-90003", WORLD_NOW, "RET-2.1", "not_delivered"),
        ("LS-90004", WORLD_NOW, "RET-2.4", "sale_item"),
        ("LS-90002", REVISION_CLOCK, "RET-2.1", "window_expired"),
    ],
)
async def test_ineligible_returns_name_the_clause_and_write_nothing(
    make_ctx: ContextFactory,
    seeded_engine: AsyncEngine,
    dataset: Dataset,
    order_id: str,
    now: datetime,
    clause: str,
    reason: str,
) -> None:
    ctx = make_ctx(now=now)
    await add_conversation(seeded_engine, ctx)

    data = _ok(
        await create_return_request(
            _return(order_id, _line_sku(dataset, order_id)), ctx
        )
    )

    assert (data.outcome, data.clause_id, data.reason_code) == (
        ReturnOutcome.INELIGIBLE,
        clause,
        reason,
    )
    assert data.request_id is None
    assert await _returns_count(seeded_engine) == 0


async def test_an_eligible_return_uses_the_order_revision_and_is_idempotent(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    # LS-90001 was placed under returns r1 (30 days): still eligible on this date,
    # while r2's 15 days would already have expired.
    ctx = make_ctx(now=REVISION_CLOCK)
    await add_conversation(seeded_engine, ctx)
    request = _return("LS-90001", _line_sku(dataset, "LS-90001"))

    first = _ok(await create_return_request(request, ctx))
    second = _ok(await create_return_request(request, ctx))

    assert first.outcome is ReturnOutcome.ELIGIBLE
    assert first.request_id
    assert second == first
    assert first.snapshot_id != ctx.policy.snapshot_id  # r1, not today's r2
    assert await _returns_count(seeded_engine) == 1


@pytest.mark.parametrize(
    ("order_id", "used"),
    [
        ("LS-90001", True),  # would be ineligible as used without a defect
        ("LS-90004", False),  # sale item: a defect would waive RET-2.4
        ("LS-90003", False),  # not delivered yet
    ],
)
async def test_a_defect_claim_goes_to_staff_with_photos_and_writes_nothing(
    make_ctx: ContextFactory,
    seeded_engine: AsyncEngine,
    dataset: Dataset,
    order_id: str,
    used: bool,
) -> None:
    ctx = make_ctx(now=REVISION_CLOCK)
    await add_conversation(seeded_engine, ctx)
    request = _return(
        order_id, _line_sku(dataset, order_id), used=used, reason=ReturnReason.DEFECT
    )

    data = _ok(await create_return_request(request, ctx))

    assert data.outcome is ReturnOutcome.STAFF_REVIEW
    assert (data.reason_code, data.photos_required) == ("defect_claim", True)
    assert (data.request_id, data.clause_id) == (None, None)
    assert await _returns_count(seeded_engine) == 0


async def test_items_must_belong_to_the_order(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    ctx = make_ctx()
    await add_conversation(seeded_engine, ctx)

    for reason in (ReturnReason.SIZE_FIT, ReturnReason.DEFECT):
        result = await create_return_request(
            _return("LS-90004", "SM001-BLK-M", reason=reason), ctx
        )
        assert _err(result).code is ErrorCode.INVALID_INPUT


async def test_a_stranger_cannot_file_a_return_and_is_sent_to_staff(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx(psid=STRANGER, now=REVISION_CLOCK)
    await add_conversation(seeded_engine, ctx)
    sku = _line_sku(dataset, "LS-90001")

    real = _err(await create_return_request(_return("LS-90001", sku), ctx))
    unknown = _err(await create_return_request(_return("LS-99999", sku), ctx))
    with_tail = await REGISTRY["create_return_request"].call_raw(
        {
            "order_id": "LS-90001",
            "phone_last4": OWNER_TAIL,
            "items": [{"sku": sku, "qty": 1, "used": False, "tags_attached": True}],
            "reason": "size_fit",
        },
        ctx,
    )

    assert real == unknown
    assert real.code is ErrorCode.FORBIDDEN
    assert [d.issue for d in real.details] == ["owner_only"]
    assert _err(with_tail).code is ErrorCode.INVALID_INPUT  # no phone path at all
    assert await _returns_count(seeded_engine) == 0
    async with seeded_engine.connect() as conn:
        assert await conn.scalar(select(func.count(OrderLookupAttempt.attempt_id))) == 0


async def test_a_newer_message_blocks_the_return_write(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx(now=REVISION_CLOCK, inbound_hwm=1)
    await add_conversation(seeded_engine, ctx, customer_turns=2)

    result = await create_return_request(
        _return("LS-90001", _line_sku(dataset, "LS-90001")), ctx
    )

    assert _err(result).code is ErrorCode.CONFLICT
    assert await _returns_count(seeded_engine) == 0


async def test_cancelled_orders_get_a_fixed_reason(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    order = next(o for o in dataset.tables["orders"] if o["status"] == "cancelled")
    psid = next(
        c["messenger_psid"]
        for c in dataset.tables["customers"]
        if c["customer_id"] == order["customer_id"]
    )
    ctx = make_ctx(psid=psid)
    await add_conversation(seeded_engine, ctx)

    data = _ok(
        await create_return_request(
            _return(order["order_id"], _line_sku(dataset, order["order_id"])), ctx
        )
    )

    assert (data.outcome, data.clause_id, data.reason_code) == (
        ReturnOutcome.INELIGIBLE,
        None,
        "order_cancelled",
    )


async def test_a_return_in_someone_elses_conversation_is_forbidden(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    await add_conversation(seeded_engine, make_ctx(psid=STRANGER))

    result = await create_return_request(
        _return("LS-90001", _line_sku(dataset, "LS-90001")),
        make_ctx(now=REVISION_CLOCK),
    )

    assert _err(result).code is ErrorCode.FORBIDDEN


async def test_items_already_requested_cannot_be_requested_again(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    ctx = make_ctx(now=REVISION_CLOCK)
    await add_conversation(seeded_engine, ctx)
    sku = _line_sku(dataset, "LS-90001")
    first = _ok(await create_return_request(_return("LS-90001", sku), ctx))

    again = _ok(
        await create_return_request(
            _return("LS-90001", sku, reason=ReturnReason.CHANGED_MIND), ctx
        )
    )

    assert first.outcome is ReturnOutcome.ELIGIBLE
    assert (again.outcome, again.reason_code) == (
        ReturnOutcome.INELIGIBLE,
        "already_requested",
    )
    assert await _returns_count(seeded_engine) == 1


@pytest.mark.parametrize(("app_mode", "found"), [("simulator", True), ("prod", False)])
async def test_the_simulator_channel_never_resolves_a_customer_in_prod(
    seeded_engine: AsyncEngine, app_mode: str, found: bool
) -> None:
    caller = VerifiedCaller("simulator", "page-1", FIXTURE_PSID)

    async with create_session_factory(seeded_engine)() as session:
        customer = await customer_for_caller(session, caller, app_mode)

    assert (customer is not None) is found


async def test_parallel_probes_never_overspend_the_order_budget(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    callers = [make_ctx(psid=f"8{n:015d}", timeout_s=30) for n in range(12)]

    results = await asyncio.gather(
        *(get_order_status(_status("LS-90003", OWNER_TAIL), c) for c in callers[:1]),
        *(get_order_status(_status("LS-90003", "0000"), c) for c in callers[1:]),
    )

    async with seeded_engine.connect() as conn:
        failures = await conn.scalar(
            select(func.count(OrderLookupAttempt.attempt_id)).where(
                OrderLookupAttempt.outcome == LookupOutcome.WRONG.value
            )
        )
    assert failures == 5  # the order lock keeps the budget exact
    suspended = [
        r
        for r in results
        if isinstance(r, Err) and [d.issue for d in r.details] == ["staff_handoff"]
    ]
    assert len(suspended) == 12 - 5 - sum(isinstance(r, Ok) for r in results)
    assert await _alerts(seeded_engine) == [
        (AlertKind.ORDER_FAILURES.value, "LS-90003", 5)
    ]


async def test_two_conversations_of_one_customer_cannot_over_return(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine, dataset: Dataset
) -> None:
    line = next(
        row for row in dataset.tables["order_lines"] if row["order_id"] == "LS-90001"
    )
    # One customer, two channel identities (Messenger and the simulator replay).
    messenger = make_ctx(now=REVISION_CLOCK, timeout_s=30)
    simulator = replace(
        make_ctx(now=REVISION_CLOCK, conversation_id="conv-2", timeout_s=30),
        caller=VerifiedCaller("simulator", "page-1", FIXTURE_PSID),
    )
    contexts = [messenger, simulator]
    for ctx in contexts:
        await add_conversation(seeded_engine, ctx)
    item = ReturnItem(sku=line["sku"], qty=line["qty"], used=False, tags_attached=True)
    requests = [
        ReturnRequestInput(order_id="LS-90001", items=(item,), reason=reason)
        for reason in (ReturnReason.SIZE_FIT, ReturnReason.CHANGED_MIND)
    ]

    results = await asyncio.gather(
        *(
            create_return_request(request, ctx)
            for request, ctx in zip(requests, contexts, strict=True)
        )
    )

    outcomes = sorted(_ok(r).outcome.value for r in results)
    assert outcomes == [ReturnOutcome.ELIGIBLE.value, ReturnOutcome.INELIGIBLE.value]
    assert await _returns_count(seeded_engine) == 1


# --- the shared guessing budget per page (2026-11-21) -------------------------------

PAGE_BUDGET = 6


async def test_guesses_spread_over_requesters_and_orders_meet_the_page_budget(
    make_ctx: ContextFactory, seeded_engine: AsyncEngine
) -> None:
    # Three failures each from two requesters, every guess on a different unknown
    # order: no requester limit and no order budget is reached, the page's is.
    for n, psid in enumerate((STRANGER, OTHER_STRANGER)):
        ctx = make_ctx(psid=psid, page_budget=PAGE_BUDGET)
        for k in range(3):
            await get_order_status(_status(f"LS-99{n}{k}0", "0000"), ctx)

    fresh = await get_order_status(
        _status("LS-90003", OWNER_TAIL),
        make_ctx(psid="3333333333333333", page_budget=PAGE_BUDGET),
    )
    other_page = await get_order_status(
        _status("LS-90003", OWNER_TAIL),
        make_ctx(psid="3333333333333333", page_id="page-2", page_budget=PAGE_BUDGET),
    )
    account_owner = await get_order_status(
        _status("LS-90003"), make_ctx(page_budget=PAGE_BUDGET)
    )
    later = WORLD_NOW + timedelta(hours=24, minutes=1)
    after_window = await get_order_status(
        _status("LS-90003", OWNER_TAIL),
        make_ctx(psid="3333333333333333", now=later, page_budget=PAGE_BUDGET),
    )

    err = _err(fresh)
    assert (err.code, err.retryable) == (ErrorCode.RATE_LIMITED, True)
    assert _ok(other_page).status == "shipped"
    assert _ok(account_owner).status == "shipped"  # owners keep direct access
    assert _ok(after_window).status == "shipped"
    page_alerts = [
        a for a in await _alerts(seeded_engine) if a[0] == "page_verification_failures"
    ]
    assert page_alerts == [(AlertKind.PAGE_FAILURES.value, "page-1", PAGE_BUDGET)]
    async with seeded_engine.connect() as conn:
        pages = set(await conn.scalars(select(OrderLookupAttempt.page_id).distinct()))
    assert pages == {"page-1", "page-2"}  # every attempt records its page
