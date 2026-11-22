"""Tool contract: typed results, the per-turn context, the registry and the wrapper.

Every tool is ``async (input, ctx) -> ToolResult[Output]``. An implementation
returns ``Ok`` or raises ``ToolError``; the ``Tool`` wrapper adds what every tool
shares:

- input validation (raw model arguments become ``INVALID_INPUT``, never a crash);
- a per-attempt timeout; reads are retried once on ``TIMEOUT`` or ``UNAVAILABLE``,
  writes never (a write can commit and still time out: the caller retries with the
  same idempotency key, which replays the stored result);
- data-store failures mapped to ``UNAVAILABLE``;
- one trace record per call with hashes of input and output, never raw values.

Authorization is checked inside each tool against ``ctx.caller``, which the channel
adapter builds after signature verification; nothing in a tool input can widen it.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import hmac
import json
import secrets
import time
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import structlog
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.exc import (
    DBAPIError,
    DisconnectionError,
    IntegrityError,
    InterfaceError,
    OperationalError,
)
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import CLOCK_OVERRIDE_MODES, AppMode, Settings, get_settings
from fashioncs.db.operations import AlertCap
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase

if TYPE_CHECKING:
    from fashioncs.tools.ports import PolicyLookup, ProductSearch

log = structlog.get_logger(__name__)

HASH_CHARS = 16


class ErrorCode(StrEnum):
    NOT_FOUND = "NOT_FOUND"
    INVALID_INPUT = "INVALID_INPUT"
    AMBIGUOUS = "AMBIGUOUS"
    UNAVAILABLE = "UNAVAILABLE"
    TIMEOUT = "TIMEOUT"
    FORBIDDEN = "FORBIDDEN"
    CONFLICT = "CONFLICT"
    RATE_LIMITED = "RATE_LIMITED"


# Outages, not bugs: other database errors (schema drift, bad SQL) take the
# internal path. The driver's class is not enough (a backend killed by Postgres
# arrives through asyncpg as ``InternalError``), so database errors are also
# classified by invalidated connection and SQLSTATE class.
STORE_DOWN_ERRORS = (
    OperationalError,
    InterfaceError,
    DisconnectionError,
    PoolTimeout,
    OSError,
)
# 08 connection exception, 40 transaction rollback (deadlock, serialization),
# 53 insufficient resources, 57 operator intervention (shutdown, terminated).
OUTAGE_SQLSTATE_CLASSES = frozenset({"08", "40", "53", "57"})
INTERNAL_CODE = "INTERNAL"


def is_outage(exc: DBAPIError) -> bool:
    """A database error that a retry on a fresh connection may get past."""
    if exc.connection_invalidated:
        return True
    state = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
    return isinstance(state, str) and state[:2] in OUTAGE_SQLSTATE_CLASSES


RETRIED_CODES = frozenset({ErrorCode.TIMEOUT, ErrorCode.UNAVAILABLE})
RETRYABLE_CODES = frozenset({*RETRIED_CODES, ErrorCode.RATE_LIMITED})


class ToolKind(StrEnum):
    READ = "read"
    WRITE = "write"


class Schema(BaseModel):
    """Base of every tool input and output: immutable, unknown fields rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Candidate(Schema):
    """One option offered with ``AMBIGUOUS``."""

    id: str
    label: str


class ErrorDetail(Schema):
    """What changed or failed, e.g. a line whose stock or price moved."""

    field: str
    issue: str
    expected: str | None = None
    actual: str | None = None


@dataclass(frozen=True, slots=True)
class Ok[T: BaseModel]:
    data: T
    as_of: datetime
    source: str
    kind: Literal["ok"] = "ok"


@dataclass(frozen=True, slots=True)
class Err:
    code: ErrorCode
    retryable: bool
    message: str
    candidates: tuple[Candidate, ...] = ()
    details: tuple[ErrorDetail, ...] = ()
    kind: Literal["err"] = "err"


type ToolResult[T: BaseModel] = Ok[T] | Err


class ToolError(Exception):
    """Raised inside a tool implementation; the wrapper turns it into ``Err``."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        candidates: Sequence[Candidate] = (),
        details: Sequence[ErrorDetail] = (),
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.candidates = tuple(candidates)
        self.details = tuple(details)

    def to_err(self) -> Err:
        return Err(
            self.code,
            self.code in RETRYABLE_CODES,
            self.message,
            self.candidates,
            self.details,
        )


# --- Context ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerifiedCaller:
    """Who is writing, as the channel adapter verified it (never from message text)."""

    channel: str
    page_id: str
    channel_user_id: str

    def key(self) -> str:
        """A stable pseudonymous key: rate limits never store the raw user id."""
        raw = "\x1f".join((self.channel, self.page_id, self.channel_user_id))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Clock(Protocol):
    def now(self) -> datetime: ...


@dataclass(frozen=True, slots=True)
class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class FixedClock:
    """A fixed instant, for tests and the simulator only (see ``ToolContext``)."""

    at: datetime

    def __post_init__(self) -> None:
        if self.at.tzinfo is None:
            raise ValueError("FixedClock needs a timezone-aware instant")

    def now(self) -> datetime:
        return self.at


@dataclass(frozen=True, slots=True)
class ToolLimits:
    read_timeout_s: float
    write_timeout_s: float
    stock_low_max: int
    stock_display_cap: int
    lookup_caller_limit: int
    lookup_caller_window_minutes: int
    lookup_max_failures: int
    lookup_alert_failures: int
    lookup_failure_window_hours: int
    lookup_order_alert_failures: int
    lookup_order_failure_budget: int
    lookup_page_failure_budget: int
    alert_page_cap: int
    alert_guard_cap: int
    alert_stale_cap: int
    alert_page_window_minutes: int
    complaint_page_limit: int
    complaint_page_window_minutes: int

    def alert_cap(self) -> AlertCap:
        return AlertCap(
            handoff=self.alert_page_cap,
            guard=self.alert_guard_cap,
            stale=self.alert_stale_cap,
            window=timedelta(minutes=self.alert_page_window_minutes),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> ToolLimits:
        return cls(
            read_timeout_s=settings.tool_read_timeout_s,
            write_timeout_s=settings.tool_write_timeout_s,
            stock_low_max=settings.stock_low_max,
            stock_display_cap=settings.stock_display_cap,
            lookup_caller_limit=settings.order_lookup_caller_limit,
            lookup_caller_window_minutes=settings.order_lookup_caller_window_minutes,
            lookup_max_failures=settings.order_lookup_max_failures,
            lookup_alert_failures=settings.order_lookup_alert_failures,
            lookup_failure_window_hours=settings.order_lookup_failure_window_hours,
            lookup_order_alert_failures=settings.order_lookup_order_alert_failures,
            lookup_order_failure_budget=settings.order_lookup_order_failure_budget,
            lookup_page_failure_budget=settings.order_lookup_page_failure_budget,
            alert_page_cap=settings.alert_page_cap,
            alert_guard_cap=settings.alert_guard_cap,
            alert_stale_cap=settings.alert_stale_cap,
            alert_page_window_minutes=settings.alert_page_window_minutes,
            complaint_page_limit=settings.complaint_page_limit,
            complaint_page_window_minutes=settings.complaint_page_window_minutes,
        )


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """What the trace keeps about one call: ids, hashes, latency and result code."""

    tool: str
    conversation_id: str
    input_hash: str
    output_hash: str | None
    code: str  # "OK" or an ErrorCode
    attempts: int
    latency_ms: float


class TraceSink(Protocol):
    def record(self, call: ToolCallRecord) -> None: ...


@dataclass(slots=True)
class MemoryTrace:
    """Collects call records for the turn trace (Phase 5 persists them)."""

    calls: list[ToolCallRecord] = field(default_factory=list)

    def record(self, call: ToolCallRecord) -> None:
        self.calls.append(call)


class ClockOverrideRefused(RuntimeError):
    """A non-system clock was given outside the test and simulator modes."""


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Everything a tool may use for one turn; built by the engine, never by the model.

    ``inbound_hwm`` is the highest inbound message seq the turn has read; write tools
    compare it at their commit point. ``knowledge`` and ``build_id`` are pinned for
    the turn; ``policy`` is the general policy subject (today's snapshot).
    """

    app_mode: AppMode
    sessions: async_sessionmaker[AsyncSession]
    clock: Clock
    conversation_id: str
    caller: VerifiedCaller
    knowledge: KnowledgeBase
    policy: PolicyContext
    build_id: str
    inbound_hwm: int
    limits: ToolLimits
    product_search: ProductSearch
    policy_lookup: PolicyLookup
    trace: TraceSink = field(default_factory=MemoryTrace)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.clock, SystemClock)
            and self.app_mode not in CLOCK_OVERRIDE_MODES
        ):
            raise ClockOverrideRefused(
                f"clock overrides are refused in app_mode={self.app_mode!r}"
            )

    def now(self) -> datetime:
        moment = self.clock.now()
        if moment.tzinfo is None:
            raise ValueError("clock returned a naive datetime")
        return moment


# --- Registry and wrapper -----------------------------------------------------------

type Impl[I: Schema, O: BaseModel] = Callable[[I, ToolContext], Awaitable[Ok[O]]]

REGISTRY: dict[str, Tool[Any, Any]] = {}


@functools.cache
def trace_key() -> bytes:
    """The trace hash key: the configured one, else random for this process.

    Keyed, a hash of a short query, a ward or a note cannot be matched against a
    dictionary of guesses by whoever reads the traces.
    """
    key = get_settings().trace_hash_key
    if key is None:
        return secrets.token_bytes(32)
    return key.get_secret_value().encode("utf-8")


def _digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    mac = hmac.new(trace_key(), raw.encode("utf-8"), hashlib.sha256)
    return mac.hexdigest()[:HASH_CHARS]


@dataclass(frozen=True, slots=True)
class Tool[I: Schema, O: BaseModel]:
    name: str
    kind: ToolKind
    input_model: type[I]
    output_model: type[O]
    impl: Impl[I, O]
    # Input fields left out of the trace hash: a hash of 4 digits is reversible.
    secret_fields: frozenset[str] = frozenset()

    @property
    def model_visible(self) -> bool:
        """Only read-only tools are ever exposed to the model."""
        return self.kind is ToolKind.READ

    def timeout_s(self, ctx: ToolContext) -> float:
        if self.kind is ToolKind.READ:
            return ctx.limits.read_timeout_s
        return ctx.limits.write_timeout_s

    async def call_raw(
        self, arguments: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult[O]:
        """Validate untrusted arguments (from the model) and call the tool."""
        try:
            inp = self.input_model.model_validate(arguments)
        except ValidationError as exc:
            fields = sorted(
                {".".join(map(str, e["loc"])) or "input" for e in exc.errors()}
            )
            err = Err(
                ErrorCode.INVALID_INPUT,
                False,
                "invalid input",
                details=tuple(ErrorDetail(field=f, issue="invalid") for f in fields),
            )
            self._record(ctx, {"invalid": fields}, None, err.code, 0, 0.0)
            return err
        return await self(inp, ctx)

    async def __call__(self, inp: I, ctx: ToolContext) -> ToolResult[O]:
        attempts = 2 if self.kind is ToolKind.READ else 1
        started = time.perf_counter()
        traced = inp.model_dump(mode="json", exclude=set(self.secret_fields))
        made = 0
        try:
            while True:
                made += 1
                result = await self._attempt(inp, ctx)
                if (
                    isinstance(result, Ok)
                    or result.code not in RETRIED_CODES
                    or made >= attempts
                ):
                    break
        except Exception as exc:
            # A bug, not an expected failure. The turn degrades to a typed error
            # (the engine hands off) instead of crashing; the log names the type and
            # the failing frame, never the message, which may carry customer data.
            latency = (time.perf_counter() - started) * 1000
            self._record(ctx, traced, None, INTERNAL_CODE, made, latency)
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            log.error(
                "tool_internal_error",
                tool=self.name,
                error=type(exc).__name__,
                at=f"{Path(frame.filename).name}:{frame.lineno}",
            )
            return Err(ErrorCode.UNAVAILABLE, False, "internal error")
        latency = (time.perf_counter() - started) * 1000
        output = result.data.model_dump(mode="json") if isinstance(result, Ok) else None
        code = "OK" if isinstance(result, Ok) else result.code.value
        self._record(ctx, traced, output, code, made, latency)
        return result

    async def _attempt(self, inp: I, ctx: ToolContext) -> ToolResult[O]:
        try:
            async with asyncio.timeout(self.timeout_s(ctx)):
                return await self.impl(inp, ctx)
        except ToolError as exc:
            return exc.to_err()
        except TimeoutError:
            return Err(ErrorCode.TIMEOUT, True, "the data store did not answer in time")
        except IntegrityError as exc:
            # A concurrent write won a unique key: the caller recomputes or replays.
            log.warning(
                "tool_integrity_error", tool=self.name, error=type(exc).__name__
            )
            return Err(ErrorCode.CONFLICT, False, "a concurrent change won; retry")
        except STORE_DOWN_ERRORS as exc:
            return self._outage(exc)
        except DBAPIError as exc:
            if not is_outage(exc):
                raise
            return self._outage(exc)

    def _outage(self, exc: BaseException) -> Err:
        log.warning("tool_store_error", tool=self.name, error=type(exc).__name__)
        return Err(ErrorCode.UNAVAILABLE, True, "the data store is unavailable")

    def _record(
        self,
        ctx: ToolContext,
        inp: Mapping[str, Any],
        output: Mapping[str, Any] | None,
        code: str,
        attempts: int,
        latency_ms: float,
    ) -> None:
        call = ToolCallRecord(
            tool=self.name,
            conversation_id=ctx.conversation_id,
            input_hash=_digest(inp),
            output_hash=_digest(output) if output is not None else None,
            code=code,
            attempts=attempts,
            latency_ms=round(latency_ms, 2),
        )
        ctx.trace.record(call)
        log.info(
            "tool_call",
            tool=call.tool,
            code=call.code,
            attempts=call.attempts,
            latency_ms=call.latency_ms,
            input_hash=call.input_hash,
        )


def tool[I: Schema, O: BaseModel](
    name: str,
    kind: ToolKind,
    input_model: type[I],
    output_model: type[O],
    *,
    secret_fields: frozenset[str] = frozenset(),
) -> Callable[[Impl[I, O]], Tool[I, O]]:
    """Register an implementation under ``name`` (names are unique)."""

    def register(impl: Impl[I, O]) -> Tool[I, O]:
        if name in REGISTRY:
            raise ValueError(f"tool {name!r} is already registered")
        unknown = secret_fields - set(input_model.model_fields)
        if unknown:
            raise ValueError(f"{name}: unknown secret fields {sorted(unknown)}")
        registered = Tool(name, kind, input_model, output_model, impl, secret_fields)
        REGISTRY[name] = registered
        return registered

    return register


def model_tools() -> list[Tool[Any, Any]]:
    """The tools the model may call in the scoped loop: read-only ones only."""
    return [t for t in REGISTRY.values() if t.model_visible]


async def call_from_model(
    name: str, arguments: Mapping[str, Any], ctx: ToolContext
) -> ToolResult[Any]:
    """The only entry point for a model-chosen tool call.

    The name comes from the model too, so a write tool or an unknown name is
    refused here rather than trusted to a dispatcher built elsewhere.
    """
    spec = REGISTRY.get(name)
    if spec is None or not spec.model_visible:
        return Err(ErrorCode.FORBIDDEN, False, "tool not available")
    return await spec.call_raw(arguments, ctx)


def ok[T: BaseModel](data: T, ctx: ToolContext, source: str) -> Ok[T]:
    """``Ok`` stamped with the context clock."""
    return Ok(data=data, as_of=ctx.now(), source=source)
