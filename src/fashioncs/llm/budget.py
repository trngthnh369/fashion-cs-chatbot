"""Budget reservation around every model call, and the turn's verdict.

``BudgetedLLM`` wraps the turn's client. Each call first reserves its worst case
on the conversation, page and global scopes (``db.budget.reserve``), then
settles at the cost its ``Usage`` reports. Retries, the fallback loop and row
16's second understanding try all pass through it, so nothing escapes the cap.

The worst case is a true upper bound: prompt tokens are bounded by the UTF-8
bytes of everything sent (a token is at least one byte) plus a fixed overhead,
priced at the higher of the input and cache-write rates, plus ``max_tokens`` at
the output rate, summed over every model that can serve the tier (a fallback
chain may bill each), times the SDK's attempts. The request is never altered
(replay hashes stay put).

``understand`` and ``general_fallback`` swallow every ``LLMError``, so the
wrapper keeps a sticky ``TurnVerdict`` the runner reads after the controller:
which budget refused, whether the provider failed, whether the model refused.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

import structlog
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import Settings
from fashioncs.db.budget import BudgetRefused, Hold, Scope, reserve, settle
from fashioncs.llm.port import (
    LLMBadRequest,
    LLMClient,
    LLMError,
    LLMOverloaded,
    LLMRateLimited,
    LLMRefused,
    LLMRequest,
    LLMResult,
    LLMUnavailable,
    Tier,
    ToolSpec,
    ToolStep,
    ToolTurn,
)
from fashioncs.llm.pricing import PER_MILLION, PriceTable, UnknownModelError, cost_usd

log = structlog.get_logger(__name__)

# Failures the provider does not bill: it answered before generating anything.
UNBILLED = (LLMRateLimited, LLMOverloaded, LLMBadRequest, LLMUnavailable)

ZERO = Decimal(0)
GLOBAL_SCOPE = "global"


class LLMBudgetExceeded(LLMError):
    """A budget scope refused the reservation: the call was never made."""

    def __init__(self, scope: str) -> None:
        super().__init__(f"budget refused: {scope.split(':', 1)[0]}")
        self.scope = scope


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    """Every budget threshold, read once from ``Settings``."""

    conversation_usd: Decimal
    conversation_window: timedelta
    page_usd: Decimal
    page_turns: int
    page_window: timedelta
    global_usd: Decimal
    global_turns: int
    global_window: timedelta
    overhead_tokens: int
    attempts: int  # one call plus the SDK's retries
    models: Mapping[Tier, tuple[str, ...]]  # every model that may serve a tier

    @classmethod
    def from_settings(cls, settings: Settings) -> BudgetLimits:
        return cls(
            conversation_usd=settings.budget_conversation_usd,
            conversation_window=timedelta(
                hours=settings.budget_conversation_window_hours
            ),
            page_usd=settings.budget_page_usd,
            page_turns=settings.budget_page_turns,
            page_window=timedelta(minutes=settings.budget_page_window_minutes),
            global_usd=settings.budget_global_usd,
            global_turns=settings.budget_global_turns,
            global_window=timedelta(minutes=settings.budget_global_window_minutes),
            overhead_tokens=settings.budget_overhead_tokens,
            attempts=1 + settings.llm_max_retries,
            models={
                Tier.FAST: (settings.llm_fast_model,),
                Tier.STRONG: (settings.llm_strong_model,),
            },
        )

    def scopes(self, conversation_id: str, page_id: str) -> tuple[Scope, ...]:
        """The three scopes, in the one order every transaction locks them."""
        return (
            Scope(
                f"conversation:{conversation_id}",
                self.conversation_usd,
                self.conversation_window,
            ),
            Scope(f"page:{page_id}", self.page_usd, self.page_window, self.page_turns),
            Scope(GLOBAL_SCOPE, self.global_usd, self.global_window, self.global_turns),
        )

    def check_priced(self, prices: PriceTable) -> None:
        """Fail loudly at construction: an unpriced model cannot be bounded."""
        for models in self.models.values():
            for model in models:
                if model not in prices:
                    raise UnknownModelError(model)


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def request_bytes(request: LLMRequest) -> int:
    return _size(request.system) + sum(_size(m.content) for m in request.messages)


def schema_bytes(schema: type[BaseModel]) -> int:
    return _size(json.dumps(schema.model_json_schema(), ensure_ascii=False))


def tools_bytes(tools: tuple[ToolSpec, ...], steps: tuple[ToolStep, ...]) -> int:
    total = sum(
        _size(t.name) + _size(t.description) + schema_bytes(t.input_schema)
        for t in tools
    )
    for step in steps:
        for call in step.turn.calls:
            raw = json.dumps(dict(call.arguments), ensure_ascii=False, default=str)
            total += _size(call.name) + _size(raw)
        for block in step.turn.replay:
            total += _size(json.dumps(dict(block), ensure_ascii=False, default=str))
        total += sum(_size(o.content) for o in step.outcomes)
    return total


def worst_case(
    request: LLMRequest, sent_bytes: int, prices: PriceTable, limits: BudgetLimits
) -> Decimal:
    """The most this call can cost: every model that may serve its tier, summed.

    A fallback chain may try each candidate in turn and each may bill its own
    attempts, so the bound is the sum over the tier's models, not the dearest.
    """
    prompt = sent_bytes + limits.overhead_tokens
    total = ZERO
    for model in limits.models[request.tier]:
        rates = prices[model].rates_for(prompt)
        total += (
            prompt * max(rates.input, rates.cache_write)
            + request.max_tokens * rates.output
        )
    return total * limits.attempts / PER_MILLION


@dataclass
class TurnVerdict:
    """What the turn's model calls ran into; sticky for the turn."""

    refused_scope: str | None = None  # the budget scope that refused first
    outage: bool = False  # a retryable provider error, or the breaker open
    model_refused: bool = False  # the model declined (row 15)
    # The provider rejected the request itself (bad key, no credit, a 4xx):
    # staff must hear of it, or every customer just gets "please rephrase".
    provider_rejected: bool = False


class BudgetedLLM:
    """``LLMClient`` reserving each call's worst case and settling its cost."""

    def __init__(
        self,
        inner: LLMClient,
        sessions: async_sessionmaker[AsyncSession],
        scopes: tuple[Scope, ...],
        prices: PriceTable,
        limits: BudgetLimits,
        clock: Callable[[], datetime],
    ) -> None:
        self._inner = inner
        self._sessions = sessions
        self._scopes = scopes
        self._prices = prices
        self._limits = limits
        self._clock = clock
        self.verdict = TurnVerdict()

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        sent = request_bytes(request) + schema_bytes(schema)
        return await self._call(
            request, sent, lambda: self._inner.structured(request, schema)
        )

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        return await self._call(
            request, request_bytes(request), lambda: self._inner.text(request)
        )

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        sent = request_bytes(request) + tools_bytes(tools, steps)
        return await self._call(
            request, sent, lambda: self._inner.tool_step(request, tools, steps)
        )

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def _call[R](
        self,
        request: LLMRequest,
        sent_bytes: int,
        run: Callable[[], Awaitable[LLMResult[R]]],
    ) -> LLMResult[R]:
        amount = worst_case(request, sent_bytes, self._prices, self._limits)
        try:
            hold = await reserve(self._sessions, self._scopes, amount, self._clock())
        except BudgetRefused as exc:
            if self.verdict.refused_scope is None:
                self.verdict.refused_scope = exc.scope
            log.warning("budget_refused", scope=exc.scope.split(":", 1)[0])
            raise LLMBudgetExceeded(exc.scope) from exc
        try:
            result = await run()
        except LLMError as exc:
            # No usage on a failure: count the worst case unless the provider
            # refused before generating (429, 529/5xx, a 4xx, unreachable).
            await self._settle(hold, ZERO if isinstance(exc, UNBILLED) else amount)
            self._note(exc)
            raise
        except BaseException:
            await self._settle(hold, amount)
            raise
        await self._settle(hold, self._actual(result, hold))
        return result

    def _note(self, exc: LLMError) -> None:
        v = self.verdict
        v.outage = v.outage or exc.retryable
        v.model_refused = v.model_refused or isinstance(exc, LLMRefused)
        v.provider_rejected = v.provider_rejected or isinstance(exc, LLMBadRequest)

    async def _settle(self, hold: Hold, actual: Decimal) -> None:
        """Settle; a ledger failure here is logged, never allowed to lose a result.

        The hold then stays reserved until its window ends: the recorded bound
        of at most one call's worst case per failure.
        """
        try:
            await settle(self._sessions, hold, actual)
        except SQLAlchemyError as exc:
            log.error("budget_settle_failed", error=type(exc).__name__)

    def _actual(self, result: LLMResult[object], hold: Hold) -> Decimal:
        try:
            actual = cost_usd(result.usage, self._prices)
        except UnknownModelError:
            log.error("budget_unpriced_model", model=result.usage.model)
            return hold.amount
        if actual > hold.amount:
            # The bound is meant to be an upper bound: say so loudly if it is not.
            log.error("budget_bound_exceeded", model=result.usage.model)
        return actual
