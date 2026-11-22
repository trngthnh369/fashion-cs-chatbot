"""The Messenger Send API as a port, and the fake that tests and demos use.

The real client is ``channels.graph_http.HttpGraph``, written against Meta's
docs (``docs/library-notes.md``); tests and demos use ``FakeGraph``, so no
request leaves the machine. The three errors are what the outbox needs to tell
apart:

- ``GraphNotSent``: the request never left, or the platform said to retry later
  (a temporary error, a rate limit with the time access returns): retried.
- ``GraphRejected``: the platform refused it: never retried.
- ``GraphUnknown``: the request may have left (a timeout): never sent again,
  reconciled by the platform's echo of our outbound id.

A sender action (``typing_on``) is its own request with only the recipient and
the action; it shows the typing bubble until a reply is sent or for 20 seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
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
    def __init__(self, code: str, retry_after: timedelta | None = None) -> None:
        super().__init__(code)
        self.retry_after = retry_after  # the platform's own wait, if it gave one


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

    async def send_action(
        self, page_id: str, token: SecretStr, recipient_id: str, action: str
    ) -> None:
        """A sender action (``typing_on``, ``typing_off``, ``mark_seen``)."""
        ...


@dataclass(frozen=True, slots=True)
class SentMessage:
    page_id: str
    recipient_id: str
    text: str
    metadata: str


@dataclass(frozen=True, slots=True)
class SentAction:
    page_id: str
    recipient_id: str
    action: str


FAKE_ACTIONS = frozenset({"typing_on", "typing_off", "mark_seen"})


@dataclass
class FakeGraph:
    """Records every send; ``failures`` raise in order, one per text call, first.

    Like the platform: a message id comes back for each text, an action has no
    answer, and an unknown action is a refused request.
    """

    failures: list[GraphError] = field(default_factory=list)
    sent: list[SentMessage] = field(default_factory=list)
    actions: list[SentAction] = field(default_factory=list)
    calls: int = 0

    async def send_action(
        self, page_id: str, token: SecretStr, recipient_id: str, action: str
    ) -> None:
        if not token.get_secret_value():
            raise GraphRejected("no_token")
        if action not in FAKE_ACTIONS:
            raise GraphRejected("graph_100")
        self.actions.append(SentAction(page_id, recipient_id, action))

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
