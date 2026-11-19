"""The ``LLMClient`` port: the only surface the engine uses to talk to a model.

Adapters (Anthropic, the fake, the fallback wrapper) implement ``LLMClient``; the
engine never imports a provider SDK. Errors are typed so callers can decide on
retry, fallback or abstention without parsing provider messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar, Literal, Protocol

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

    async def aclose(self) -> None:
        """Release connections the adapter owns; call once at shutdown."""
        ...
