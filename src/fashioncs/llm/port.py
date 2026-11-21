"""The ``LLMClient`` port: the only surface the engine uses to talk to a model.

Adapters (Anthropic, the fake, the fallback wrapper) implement ``LLMClient``; the
engine never imports a provider SDK. Errors are typed so callers can decide on
retry, fallback or abstention without parsing provider messages.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Literal, Protocol

from pydantic import BaseModel

Effort = Literal["low", "medium", "high"]


class Tier(StrEnum):
    """Model tier; settings map each tier to a concrete model id."""

    FAST = "fast"
    STRONG = "strong"


@dataclass(frozen=True, slots=True)
class Message:
    """One conversation turn sent to the model."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """A provider-neutral request.

    ``system`` is the stable, cacheable prefix: keep per-turn data out of it, or
    every call pays the cache-write premium on bytes that are never read back.
    Sampling parameters are deliberately absent: current Claude models reject them.
    """

    system: str
    messages: tuple[Message, ...]
    tier: Tier = Tier.FAST
    effort: Effort = "low"
    max_tokens: int = 1024
    # Total deadline for the call, SDK retries and backoff included.
    timeout_s: float = 10.0

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("LLMRequest needs at least one message")
        if self.messages[0].role != "user":
            raise ValueError("the first message must have role 'user'")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool the model may call; ``input_schema`` describes, code still validates."""

    name: str
    description: str
    input_schema: type[BaseModel]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One call the model asked for; ``arguments`` is untrusted JSON."""

    call_id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """The model's answer in a tool loop: calls to run, or none when it is done.

    ``replay`` holds the provider's own content blocks for this turn (thinking,
    tool use), sent back unchanged with the results; adapters that need nothing
    leave it empty.
    """

    calls: tuple[ToolCall, ...]
    replay: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """What code returned for one call (JSON text, or an error message)."""

    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolStep:
    """One finished round of a tool loop: the model's turn and every outcome."""

    turn: ToolTurn
    outcomes: tuple[ToolOutcome, ...]

    def __post_init__(self) -> None:
        asked = [c.call_id for c in self.turn.calls]
        answered = [o.call_id for o in self.outcomes]
        if not asked or sorted(asked) != sorted(answered):
            raise ValueError("a tool step answers each call of its turn exactly once")


@dataclass(frozen=True, slots=True)
class Usage:
    """Token accounting for one call.

    ``input_tokens`` is the uncached remainder only; the full prompt size is
    ``input_tokens + cache_read_tokens + cache_write_tokens``.
    """

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    model: str
    latency_ms: int

    @property
    def prompt_tokens(self) -> int:
        """Total prompt size, cached and uncached."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass(frozen=True, slots=True)
class LLMResult[T]:
    """Content plus the usage that produced it."""

    content: T
    usage: Usage
    request_id: str | None = field(default=None)


class LLMError(Exception):
    """Base class for every port error."""

    retryable: ClassVar[bool] = False

    def __init__(self, message: str, *, model: str | None = None) -> None:
        super().__init__(message)
        self.model = model


class LLMRateLimited(LLMError):
    """Provider returned 429."""

    retryable = True


class LLMOverloaded(LLMError):
    """Provider is overloaded (529) or failing server-side (5xx)."""

    retryable = True


class LLMTimeout(LLMError):
    """The call exceeded its total deadline (``timeout_s``, retries included)."""

    retryable = True


class LLMUnavailable(LLMError):
    """Provider unreachable, or every fallback candidate is cooling down."""

    retryable = True


class LLMRefused(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


class LLMTruncated(LLMError):
    """Output hit ``max_tokens`` before completing."""


class LLMInvalidOutput(LLMError):
    """Structured output was missing or failed schema validation."""


class LLMBadRequest(LLMError):
    """The request itself is wrong (4xx other than 429): a bug, never retried."""


class LLMClient(Protocol):
    """Port implemented by every model adapter."""

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        """Return ``schema`` validated from the model's JSON output."""
        ...

    async def text(self, request: LLMRequest) -> LLMResult[str]:
        """Return the model's plain-text reply."""
        ...

    async def tool_step(
        self,
        request: LLMRequest,
        tools: tuple[ToolSpec, ...],
        steps: tuple[ToolStep, ...] = (),
    ) -> LLMResult[ToolTurn]:
        """One round of a tool loop: ``request.messages``, then ``steps`` so far.

        The caller runs the calls (validated, read-only, bounded) and asks again
        with one more step; an answer with no calls ends the loop. The loop's
        final answer is a separate ``structured`` call.
        """
        ...

    async def aclose(self) -> None:
        """Release connections the adapter owns; call once at shutdown."""
        ...
