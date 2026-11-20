"""The shared tool wrapper: validation, timeouts, retries, error mapping and traces."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any, cast

import pytest
from pydantic import Field
from sqlalchemy.exc import (
    IntegrityError,
    InternalError,
    OperationalError,
    ProgrammingError,
)

import fashioncs.tools as tools
from fashioncs.config import Settings
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.tools.authz import escalation_step
from fashioncs.tools.base import (
    ClockOverrideRefused,
    Err,
    ErrorCode,
    FixedClock,
    MemoryTrace,
    Ok,
    Schema,
    SystemClock,
    Tool,
    ToolContext,
    ToolError,
    ToolKind,
    ToolLimits,
    VerifiedCaller,
    call_from_model,
    is_outage,
    ok,
    tool,
)
from fashioncs.tools.fakes import FakePolicyLookup, FakeProductSearch

NOW = datetime(2026, 11, 20, 13, tzinfo=UTC)
CALLER = VerifiedCaller("messenger", "page-1", "psid-1")


class Ping(Schema):
    order_id: str = Field(pattern=r"^LS-\d{5}$")
    phone_last4: str | None = None


class Pong(Schema):
    value: int


def make_ctx(
    knowledge: KnowledgeBase,
    *,
    app_mode: str = "test",
    clock: Any = None,
    read_timeout: float = 0.5,
) -> ToolContext:
    limits = replace(
        ToolLimits.from_settings(Settings(_env_file=None)),
        read_timeout_s=read_timeout,
        write_timeout_s=read_timeout,
    )
    return ToolContext(
        app_mode=app_mode,
        sessions=cast(Any, None),
        clock=clock or FixedClock(NOW),
        conversation_id="conv-1",
        caller=CALLER,
        knowledge=knowledge,
        policy=PolicyContext.general(knowledge, date(2026, 11, 20)),
        build_id="build-test",
        inbound_hwm=0,
        limits=limits,
        product_search=FakeProductSearch([]),
        policy_lookup=FakePolicyLookup(),
        trace=MemoryTrace(),
    )


class Flaky:
    """Fails with the given errors in turn, then succeeds."""

    def __init__(self, *failures: BaseException) -> None:
        self.failures = list(failures)
        self.calls = 0

    async def __call__(self, inp: Ping, ctx: ToolContext) -> Ok[Pong]:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return ok(Pong(value=self.calls), ctx, "test")


def _tool(impl: Any, kind: ToolKind = ToolKind.READ) -> Tool[Ping, Pong]:
    return Tool("ping", kind, Ping, Pong, impl, frozenset({"phone_last4"}))


def _db_down() -> OperationalError:
    return OperationalError("SELECT 1", {}, ConnectionError("down"))


async def test_a_read_is_retried_once_on_unavailable(knowledge: KnowledgeBase) -> None:
    impl = Flaky(_db_down())

    result = await _tool(impl)(Ping(order_id="LS-10001"), make_ctx(knowledge))

    assert isinstance(result, Ok)
    assert impl.calls == 2


async def test_a_read_gives_up_after_the_second_failure(
    knowledge: KnowledgeBase,
) -> None:
    impl = Flaky(_db_down(), OSError("refused"))
    ctx = make_ctx(knowledge)

    result = await _tool(impl)(Ping(order_id="LS-10001"), ctx)

    assert isinstance(result, Err)
    assert (result.code, result.retryable) == (ErrorCode.UNAVAILABLE, True)
    trace = cast(MemoryTrace, ctx.trace)
    assert trace.calls[-1].attempts == 2


async def test_a_write_is_never_retried(knowledge: KnowledgeBase) -> None:
    impl = Flaky(_db_down())

    result = await _tool(impl, ToolKind.WRITE)(
        Ping(order_id="LS-10001"), make_ctx(knowledge)
    )

    assert isinstance(result, Err)
    assert impl.calls == 1


async def test_a_slow_call_times_out(knowledge: KnowledgeBase) -> None:
    async def slow(inp: Ping, ctx: ToolContext) -> Ok[Pong]:
        await asyncio.sleep(1)
        return ok(Pong(value=1), ctx, "test")

    result = await _tool(slow)(
        Ping(order_id="LS-10001"), make_ctx(knowledge, read_timeout=0.01)
    )

    assert isinstance(result, Err)
    assert result.code is ErrorCode.TIMEOUT


async def test_a_tool_error_is_not_retried(knowledge: KnowledgeBase) -> None:
    impl = Flaky(ToolError(ErrorCode.NOT_FOUND, "no such order"))

    result = await _tool(impl)(Ping(order_id="LS-10001"), make_ctx(knowledge))

    assert result == Err(ErrorCode.NOT_FOUND, False, "no such order")
    assert impl.calls == 1


async def test_model_arguments_are_validated_into_invalid_input(
    knowledge: KnowledgeBase,
) -> None:
    impl = Flaky()
    ctx = make_ctx(knowledge)

    result = await _tool(impl).call_raw({"order_id": "x", "admin": True}, ctx)

    assert isinstance(result, Err)
    assert result.code is ErrorCode.INVALID_INPUT
    assert {d.field for d in result.details} == {"order_id", "admin"}
    assert impl.calls == 0


async def test_the_trace_holds_hashes_and_never_secret_fields(
    knowledge: KnowledgeBase,
) -> None:
    ctx = make_ctx(knowledge)
    tool_ = _tool(Flaky())

    await tool_(Ping(order_id="LS-10001", phone_last4="1234"), ctx)
    await tool_(Ping(order_id="LS-10001", phone_last4="9999"), ctx)

    first, second = cast(MemoryTrace, ctx.trace).calls
    assert first.input_hash == second.input_hash  # the digits are not hashed
    assert "1234" not in repr(first)
    assert first.code == "OK"
    assert first.output_hash is not None


def test_clock_overrides_are_refused_outside_test_and_simulator(
    knowledge: KnowledgeBase,
) -> None:
    with pytest.raises(ClockOverrideRefused):
        make_ctx(knowledge, app_mode="prod")
    with pytest.raises(ClockOverrideRefused):
        make_ctx(knowledge, app_mode="dev")
    assert make_ctx(knowledge, app_mode="simulator").now() == NOW
    assert make_ctx(knowledge, app_mode="prod", clock=SystemClock()).now().tzinfo


def test_a_fixed_clock_must_be_timezone_aware() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        FixedClock(datetime(2026, 11, 20))


def test_registry_holds_all_fourteen_tools_and_exposes_reads_only() -> None:
    assert len(tools.REGISTRY) == 14
    visible = {t.name for t in tools.model_tools()}
    assert visible.isdisjoint(
        {"create_draft_order", "create_return_request", "handoff_to_staff"}
    )
    assert len(visible) == 11


def test_tool_names_are_unique() -> None:
    with pytest.raises(ValueError, match="already registered"):
        tool("get_product", ToolKind.READ, Ping, Pong)(Flaky())


def test_secret_fields_must_exist() -> None:
    with pytest.raises(ValueError, match="unknown secret fields"):
        tool("brand_new", ToolKind.READ, Ping, Pong, secret_fields=frozenset({"pin"}))(
            Flaky()
        )


def test_caller_key_is_stable_and_pseudonymous() -> None:
    key = CALLER.key()

    assert key == VerifiedCaller("messenger", "page-1", "psid-1").key()
    assert "psid-1" not in key
    assert key != VerifiedCaller("messenger", "page-2", "psid-1").key()


async def test_an_unexpected_error_becomes_a_traced_non_retryable_error(
    knowledge: KnowledgeBase,
) -> None:
    impl = Flaky(KeyError("customer 0100123456"))
    ctx = make_ctx(knowledge)

    result = await _tool(impl)(Ping(order_id="LS-10001"), ctx)

    assert result == Err(ErrorCode.UNAVAILABLE, False, "internal error")
    assert impl.calls == 1
    assert cast(MemoryTrace, ctx.trace).calls[-1].code == "INTERNAL"


async def test_a_lost_unique_race_is_a_conflict(knowledge: KnowledgeBase) -> None:
    impl = Flaky(IntegrityError("INSERT", {}, ValueError("duplicate key")))

    result = await _tool(impl, ToolKind.WRITE)(
        Ping(order_id="LS-10001"), make_ctx(knowledge)
    )

    assert isinstance(result, Err)
    assert (result.code, result.retryable) == (ErrorCode.CONFLICT, False)


async def test_a_schema_error_is_not_reported_as_an_outage(
    knowledge: KnowledgeBase,
) -> None:
    impl = Flaky(ProgrammingError("SELECT nope", {}, ValueError("undefined column")))

    result = await _tool(impl)(Ping(order_id="LS-10001"), make_ctx(knowledge))

    assert result == Err(ErrorCode.UNAVAILABLE, False, "internal error")
    assert impl.calls == 1


# Arabic-Indic and full-width digits match \d but are not ASCII.
@pytest.mark.parametrize(
    "digits", ["\u0660\u0660\u0660\u0660", "\uff10\uff11\uff12\uff13", "12\uff134"]
)
async def test_non_ascii_digits_are_invalid_input(
    knowledge: KnowledgeBase, digits: str
) -> None:
    result = await tools.REGISTRY["get_order_status"].call_raw(
        {"order_id": "LS-90003", "phone_last4": digits}, make_ctx(knowledge)
    )

    assert isinstance(result, Err)
    assert result.code is ErrorCode.INVALID_INPUT


async def test_non_ascii_digits_in_an_order_id_are_invalid_input(
    knowledge: KnowledgeBase,
) -> None:
    result = await tools.REGISTRY["get_order_status"].call_raw(
        {"order_id": "LS-\uff19\uff10\uff10\uff10\uff13"}, make_ctx(knowledge)
    )

    assert isinstance(result, Err)
    assert result.code is ErrorCode.INVALID_INPUT


@pytest.mark.parametrize("name", ["create_draft_order", "handoff_to_staff", "drop"])
async def test_the_model_cannot_call_write_or_unknown_tools(
    knowledge: KnowledgeBase, name: str
) -> None:
    result = await call_from_model(name, {}, make_ctx(knowledge))

    assert result == Err(ErrorCode.FORBIDDEN, False, "tool not available")


async def test_the_model_reaches_read_tools(knowledge: KnowledgeBase) -> None:
    result = await call_from_model("get_order_status", {}, make_ctx(knowledge))

    assert isinstance(result, Err)
    assert result.code is ErrorCode.INVALID_INPUT  # validated, so it got through


class _DriverError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__("driver error")
        self.sqlstate = sqlstate


@pytest.mark.parametrize(
    ("sqlstate", "outage"),
    [
        ("57P01", True),
        ("08006", True),
        ("40P01", True),
        ("53300", True),
        ("42703", False),
    ],
)
def test_database_errors_are_classified_by_sqlstate(
    sqlstate: str, outage: bool
) -> None:
    error = InternalError("SELECT 1", {}, _DriverError(sqlstate))

    assert is_outage(error) is outage


@pytest.mark.parametrize(
    ("failures", "expected"),
    [
        (4, False),
        (5, True),
        (6, False),
        (10, True),
        (15, False),
        (20, True),
        (40, True),
    ],
)
def test_order_alerts_escalate_at_the_threshold_and_each_doubling(
    failures: int, expected: bool
) -> None:
    assert escalation_step(failures, 5) is expected
