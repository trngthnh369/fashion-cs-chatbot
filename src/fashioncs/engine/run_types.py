"""The turn runner's types and pure helpers (split out of ``runner.py``).

``Loaded`` is what one message's load read; ``Step`` is what a run leads to;
``Saved`` is the outcome of the final compare-and-set. The helpers are pure
functions of the memory and the saved commit intent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal, Protocol, assert_never

from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.guards import Guard
from fashioncs.engine.commit import CommitResult
from fashioncs.engine.controller import TurnOutcome
from fashioncs.engine.drafts import CommitKind
from fashioncs.engine.llm_outcome import Reaction
from fashioncs.engine.memory import Memory, Pending
from fashioncs.engine.render import AskKind, Segment
from fashioncs.engine.routing import Flow
from fashioncs.engine.state import CommitIntent, ConversationState
from fashioncs.engine.understanding import Entities, Language, Understanding
from fashioncs.llm.port import Message
from fashioncs.tools.base import ToolContext, VerifiedCaller

HISTORY_TURNS = 6
# Resumes ending in an unknown result before the write is handed to staff.
MAX_COMMIT_ATTEMPTS = 3
# A draft left this long without a message is dropped (its contact details too).
DRAFT_TTL = timedelta(hours=72)
FLOW_OF_KIND: dict[CommitKind, Flow] = {
    "draft_order": Flow.ORDER_CAPTURE,
    "return_request": Flow.RETURN_EXCHANGE,
    "handoff": Flow.COMPLAINT,
}
# Only drafts are confirmed again after an abort; a handoff never aborts.
RECONFIRM_OF_KIND: dict[CommitKind, AskKind] = {
    "draft_order": AskKind.RECONFIRM,
    "return_request": AskKind.CONFIRM_RETURN,
}


class StateConflict(RuntimeError):
    """Another writer saved this conversation's state first; the job retries."""


class Superseded(RuntimeError):
    """A newer message of the chat arrived before this turn had any effect:
    nothing is saved, and the job runs the turn again with every message."""


class LostLock(RuntimeError):
    """The job no longer holds this chat (its lease was taken over): nothing
    may be written; the new holder runs the turn."""


class TurnFence(Protocol):
    """The job's hold on the chat, checked inside every state save.

    ``check`` raises ``LostLock`` when the hold is gone, and ``Superseded``
    when ``supersede`` is set and a newer message waits (the attempt has had
    no effect yet that a rerun would repeat or lose).
    """

    async def check(self, session: AsyncSession, supersede: bool) -> None: ...


class Contexts(Protocol):
    """A turn's tool context. ``caller`` is the loaded conversation's customer,
    never anything the model or the message said: authorization rests on it.
    """

    def __call__(
        self, conversation_id: str, inbound_hwm: int, caller: VerifiedCaller
    ) -> ToolContext: ...


@dataclass(frozen=True, slots=True)
class Inbound:
    caller: VerifiedCaller
    inbound_id: str
    text: str
    image_present: bool = False
    # Earlier messages of the same burst, oldest first: each is stored as its
    # own turn, and one turn answers them with this one.
    parts: tuple[InboundPart, ...] = ()
    fence: TurnFence | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class InboundPart:
    inbound_id: str
    text: str


RunKind = Literal[
    "replied", "silent", "duplicate", "takeover", "unavailable", "guarded"
]
# Why the job must run this message again: a write still to finish (held, an
# unknown result, the kill switch on), or a page or global budget that refused.
Retry = Literal["write", "shared_budget"]


@dataclass(frozen=True, slots=True)
class RunOutcome:
    kind: RunKind
    conversation_id: str
    reply: str | None = None
    turn: TurnOutcome | None = None
    commit: CommitResult | None = None
    guard: Guard | None = None  # the pre-guard or send condition that fired
    reaction: Reaction | None = None  # a model failure or budget the turn met
    retry: Retry | None = None  # set: the job runs the message again at retry_at
    retry_at: datetime | None = None
    # What ``reply`` rendered, when it was sent: the evaluation grades these
    # typed segments, never the reply text (Phase 7). They carry customer data
    # (order ids, draft contacts): never log or trace them (kept out of repr).
    said: tuple[Segment, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class Loaded:
    conversation_id: str
    page_id: str
    channel: str
    user_id: str  # the customer on the channel: the reply's recipient
    seq: int
    hwm: int
    version: int
    state: ConversationState
    takeover: bool
    disabled: bool  # the kill switch, globally or for this page
    newest_customer_at: datetime  # the 24-hour window's anchor (receive time)
    history: tuple[Message, ...]
    # The burst this turn answers: every stored customer message after the last
    # handled one (and after a saved intent's confirming message), joined.
    text: str = ""
    first_seq: int = 0  # its first message: the key of its turn count and guards
    fence: TurnFence | None = None

    @property
    def caller(self) -> VerifiedCaller:
        """The tools' caller: the sender the channel verified for this turn's
        message (``Inbound.caller``), which owns the loaded conversation."""
        return VerifiedCaller(self.channel, self.page_id, self.user_id)


@dataclass(frozen=True, slots=True)
class Saved:
    version: int
    sent: bool  # False: the reply was withheld (staff took the chat meanwhile)
    killed: bool = False  # withheld by the kill switch rather than a takeover


@dataclass(frozen=True, slots=True)
class Step:
    """What a run leads to: the next memory, what to say, the intent to keep."""

    memory: Memory
    segments: tuple[Segment, ...] = ()
    keep: CommitIntent | None = None
    commit: CommitResult | None = None
    advance: bool = True  # False: the job's retry must see this message again
    refused: bool = False  # the spent-budget template answers this message


def without_draft(memory: Memory, kind: CommitKind) -> Memory:
    if kind == "draft_order":
        return replace(memory, order=None, pending=None)
    if kind == "return_request":
        return replace(memory, ret=None, pending=None)
    if kind == "handoff":
        return replace(memory, pending=None)
    assert_never(kind)


def after_abort(memory: Memory, intent: CommitIntent) -> Memory:
    """The draft must be quoted and confirmed again; its version moves on."""
    if intent.kind == "handoff":  # pragma: no cover - a handoff never aborts
        return replace(memory, pending=None)
    flow = FLOW_OF_KIND[intent.kind]
    pending = Pending(flows=(flow.value,), ask=RECONFIRM_OF_KIND[intent.kind].value)
    if intent.kind == "draft_order":
        if memory.order is None:
            return replace(memory, pending=None)
        order = memory.order.changed(aborts=memory.order.aborts + 1)
        return replace(memory, order=order, pending=pending)
    if memory.ret is None:
        return replace(memory, pending=None)
    ret = memory.ret.changed(aborts=memory.ret.aborts + 1)
    return replace(memory, ret=ret, pending=pending)


def aborts_of(memory: Memory, kind: CommitKind) -> int:
    if kind == "handoff":  # pragma: no cover - a handoff never aborts
        return 0
    draft = memory.order if kind == "draft_order" else memory.ret
    return draft.aborts if draft is not None else 0


def neutral(language: Language) -> Understanding:
    """A message that says nothing: used to show a draft again after an abort."""
    return Understanding(
        text="",
        mode="accented",
        intents=(),
        entities=Entities(),
        restored=None,
        language=language,
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
        image_present=False,
        source="model",
    )


def expired(state: ConversationState, updated_at: datetime, now: datetime) -> bool:
    has_draft = state.order is not None or state.ret is not None
    return has_draft and now - updated_at > DRAFT_TTL
