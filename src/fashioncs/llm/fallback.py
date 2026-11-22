"""Ordered provider fallback with a per-candidate cooldown.

Idea credited to GoClaw ``internal/providers/model_fallback.go`` (ideas only, no
code copied: that project is CC BY-NC 4.0).

Only retryable errors (rate limit, overload, timeout, unreachable) move on to the
next candidate. Non-retryable errors (bad request, refusal, invalid output,
truncation) raise immediately: cycling them through other providers would hide a
broken prompt or schema behind extra latency and cost.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

import structlog
from pydantic import BaseModel

from fashioncs.config import Settings
from fashioncs.llm.port import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResult,
    LLMUnavailable,
    ToolSpec,
    ToolStep,
    ToolTurn,
)

log = structlog.get_logger(__name__)

Clock = Callable[[], float]


@dataclass(slots=True)
class _CandidateState:
    consecutive_failures: int = 0
    cooldown_until: float = 0.0


@dataclass(frozen=True, slots=True)
class Candidate:
    """A named adapter in the fallback order."""

    name: str
    client: LLMClient


class FallbackLLM:
    """``LLMClient`` that tries candidates in order, skipping cooling-down ones."""

    def __init__(
        self,
        candidates: Sequence[Candidate],
        *,
        failure_threshold: int = 3,
        cooldown_s: float = 60.0,
        clock: Clock = time.monotonic,
    ) -> None:
        if not candidates:
            raise ValueError("FallbackLLM needs at least one candidate")
        names = [c.name for c in candidates]
        if len(set(names)) != len(names):
            raise ValueError(f"candidate names must be unique: {names}")
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_s <= 0:
            raise ValueError("cooldown_s must be positive")
        self._candidates = tuple(candidates)
        self._state = {c.name: _CandidateState() for c in candidates}
        self._threshold = failure_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock

    @classmethod
    def from_settings(
        cls,
        candidates: Sequence[Candidate],
        settings: Settings,
        clock: Clock = time.monotonic,
    ) -> FallbackLLM:
        """The breaker with its thresholds from config (the one source)."""
        return cls(
            candidates,
            failure_threshold=settings.llm_fallback_failure_threshold,
            cooldown_s=settings.llm_fallback_cooldown_s,
            clock=clock,
        )

    def is_cooling_down(self, name: str) -> bool:
        """Return whether candidate ``name`` is currently skipped."""
        return self._state[name].cooldown_until > self._clock()

    def is_open(self) -> bool:
        """The breaker is open: every candidate is cooling down, no call would run."""
        return all(self.is_cooling_down(c.name) for c in self._candidates)

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        return await self._run(lambda c: c.structured(request, schema))

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        return await self._run(lambda c: c.text(request))

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        # A candidate switch mid-loop is safe: replayed provider blocks another
        # model cannot read are dropped by that provider, tool ids stay valid.
        return await self._run(lambda c: c.tool_step(request, tools, steps))

    async def aclose(self) -> None:
        """Close every candidate, even when one of them fails to close."""
        results = await asyncio.gather(
            *(c.client.aclose() for c in self._candidates), return_exceptions=True
        )
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            raise errors[0]

    async def _run[R](
        self, call: Callable[[LLMClient], Awaitable[LLMResult[R]]]
    ) -> LLMResult[R]:
        last_error: LLMError | None = None
        for candidate in self._candidates:
            if self.is_cooling_down(candidate.name):
                continue
            try:
                result = await call(candidate.client)
            except LLMError as exc:
                if not exc.retryable:
                    # A request-level failure is not the provider's fault.
                    self._record_success(candidate.name)
                    raise
                self._record_failure(candidate.name, exc)
                last_error = exc
                continue
            self._record_success(candidate.name)
            return result
        if last_error is not None:
            # Keep the typed error (rate limit vs timeout) for the caller's metrics.
            raise last_error
        raise LLMUnavailable("all candidates are cooling down")

    def _record_success(self, name: str) -> None:
        self._state[name] = _CandidateState()

    def _record_failure(self, name: str, exc: LLMError) -> None:
        state = self._state[name]
        state.consecutive_failures += 1
        if state.consecutive_failures >= self._threshold:
            # The count is kept (half-open): after the cooldown one more failure
            # re-trips it at once, instead of costing N more full-deadline calls.
            state.cooldown_until = self._clock() + self._cooldown_s
            log.warning(
                "llm.candidate_cooldown",
                candidate=name,
                cooldown_s=self._cooldown_s,
                error=type(exc).__name__,
            )
