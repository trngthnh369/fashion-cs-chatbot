"""The Messenger Send API as a port, and the fake that tests and demos use.

Only the fake exists in this slice: no request ever leaves the machine. The
real client is written against the verified Graph docs (Phase 6 verification
task). The three errors are what the outbox needs to tell apart:

- ``GraphNotSent``: the request never left (no connection): safe to retry.
- ``GraphRejected``: the platform answered with an error: never retried.
- ``GraphUnknown``: the request may have left (a timeout): never sent again,
  reconciled by the platform's echo of our outbound id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from pydantic import SecretStr

# The outbox ``reason`` column: a longer code would fail the row's update.
CODE_CHARS = 32


class GraphError(Exception):
    """A failed send; ``code`` is a short token, never the platform's text."""

    def __init__(self, code: str) -> None:
        bounded = code[:CODE_CHARS]
        super().__init__(bounded)
        self.code = bounded


class GraphNotSent(GraphError):
    pass


class GraphRejected(GraphError):
    pass


class GraphUnknown(GraphError):
    pass


class GraphApi(Protocol):
    async def send_text(
        self,
        page_id: str,
        token: SecretStr,
        recipient_id: str,
        text: str,
        metadata: str,
    ) -> str:
        """Send ``text``; return the platform message id. ``metadata`` is echoed."""
        ...


@dataclass(frozen=True, slots=True)
class SentMessage:
    page_id: str
    recipient_id: str
    text: str
    metadata: str


@dataclass
class FakeGraph:
    """Records every send; ``failures`` raise in order, one per call, first."""

    failures: list[GraphError] = field(default_factory=list)
    sent: list[SentMessage] = field(default_factory=list)
    calls: int = 0

    async def send_text(
        self,
        page_id: str,
        token: SecretStr,
        recipient_id: str,
        text: str,
        metadata: str,
    ) -> str:
        self.calls += 1
        if not token.get_secret_value():
            raise GraphRejected("no_token")
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, GraphUnknown):
                # The request left: the platform has it, the answer was lost.
                self.sent.append(SentMessage(page_id, recipient_id, text, metadata))
            raise failure
        self.sent.append(SentMessage(page_id, recipient_id, text, metadata))
        return f"m_fake_{self.calls}"
