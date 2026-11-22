"""The saved conversation state: ``Memory`` plus at most one commit intent.

Stored as JSON in ``conversations.state`` and written by compare-and-set on
``conversations.state_version`` (``db.conversations.save_state``). Only code-made
values go in: the register pair code chose, products tools returned, the
questions flows asked, slots the customer gave (never the phone tail), drafts and
the intent of a write. Reading refuses an unknown schema version or an unknown
register, flow or ask, so a corrupted row fails loudly instead of steering a turn.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from fashioncs.domain.sizing import FitPref
from fashioncs.engine.drafts import CommitKind, OrderDraft, ReturnDraft
from fashioncs.engine.memory import EMPTY, Focus, Memory, Pending, Slots
from fashioncs.engine.register import DEFAULT, PAIRS, Register
from fashioncs.engine.render import AskKind
from fashioncs.engine.routing import Flow

SCHEMA_VERSION: Literal[1] = 1
REGISTERS = {(r.self_term, r.addr_term): r for r in (DEFAULT, *PAIRS.values())}


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CommitIntent(_Model):
    """A write the runner decided to make; saved before the write tool runs.

    ``inbound_hwm`` is the mark of the turn whose "yes" confirmed it: a resume
    calls the tool with that mark, so a newer customer message aborts a write that
    was never made, while one that was made replays. ``inbound_seq`` is that
    turn's message: a retry of the same message resumes without re-reading it.
    """

    kind: CommitKind
    payload: dict[str, Any]  # the tool input, idempotency key included
    key: str
    version: int
    inbound_hwm: int
    inbound_seq: int
    language: Literal["vi", "en"] = "vi"  # of the confirming turn
    attempts: int = 0  # resumes that ended in an unknown result
    # When commit point 1 saved it: the held-write bound counts from here.
    at: datetime | None = None


class ConversationState(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    register_pair: tuple[str, str] = (DEFAULT.self_term, DEFAULT.addr_term)
    focus: tuple[str, str] | None = None
    pending_flows: tuple[str, ...] = ()
    pending_ask: str | None = None
    order_id: str | None = None
    height_cm: int | None = None
    weight_kg: int | None = None
    usual_size: str | None = None
    fit_pref: FitPref | None = None
    order: OrderDraft | None = None
    ret: ReturnDraft | None = None
    commit: CommitIntent | None = None
    handled_seq: int = 0  # the last customer message this state answered
    # The last customer message the spent-budget template was given for: a
    # replay of it says nothing more (saved with the template, one write).
    refused_seq: int = 0
    # The last language code was sure of: a bare "ok" does not switch it.
    language: Literal["vi", "en"] = "vi"

    @field_validator("register_pair")
    @classmethod
    def _known_register(cls, value: tuple[str, str]) -> tuple[str, str]:
        if value not in REGISTERS:
            raise ValueError(f"unknown register {value!r}")
        return value

    @field_validator("pending_flows")
    @classmethod
    def _known_flows(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(Flow(f).value for f in value)

    @field_validator("pending_ask")
    @classmethod
    def _known_ask(cls, value: str | None) -> str | None:
        return AskKind(value).value if value is not None else None

    def memory(self) -> Memory:
        pending = (
            Pending(flows=self.pending_flows, ask=self.pending_ask)
            if self.pending_ask is not None and self.pending_flows
            else None
        )
        return Memory(
            register=REGISTERS[self.register_pair],
            focus=Focus(*self.focus) if self.focus is not None else None,
            pending=pending,
            slots=Slots(
                order_id=self.order_id,
                height_cm=self.height_cm,
                weight_kg=self.weight_kg,
                usual_size=self.usual_size,
                fit_pref=self.fit_pref,
            ),
            order=self.order,
            ret=self.ret,
        )


def state_of(
    memory: Memory,
    *,
    commit: CommitIntent | None = None,
    handled_seq: int = 0,
    refused_seq: int = 0,
    language: Literal["vi", "en"] = "vi",
) -> ConversationState:
    reg: Register = memory.register
    s = memory.slots
    return ConversationState(
        register_pair=(reg.self_term, reg.addr_term),
        focus=(memory.focus.style_code, memory.focus.name) if memory.focus else None,
        pending_flows=memory.pending.flows if memory.pending else (),
        pending_ask=memory.pending.ask if memory.pending else None,
        order_id=s.order_id,
        height_cm=s.height_cm,
        weight_kg=s.weight_kg,
        usual_size=s.usual_size,
        fit_pref=s.fit_pref,
        order=memory.order,
        ret=memory.ret,
        commit=commit,
        handled_seq=handled_seq,
        refused_seq=refused_seq,
        language=language,
    )


def decode(raw: dict[str, Any] | None) -> ConversationState:
    """The saved state; an empty row is a new conversation."""
    if not raw:
        return state_of(EMPTY)
    return ConversationState.model_validate(raw)


def without_personal_data(state: ConversationState) -> ConversationState:
    """An idle conversation's state with its drafts and personal slots dropped.

    The order draft holds a name, a phone and an address, and the slots a height,
    a weight and an order id. A saved write intent is kept: it is the record of
    a confirmed request (the retention job counts it instead).
    """
    return state.model_copy(
        update={
            "order": None,
            "ret": None,
            "pending_flows": (),
            "pending_ask": None,
            "order_id": None,
            "height_cm": None,
            "weight_kg": None,
            "usual_size": None,
            "fit_pref": None,
        }
    )


def encode(state: ConversationState) -> dict[str, Any]:
    return state.model_dump(mode="json")


def draft_version(state: ConversationState) -> int:
    """The number write tools compare at their commit point."""
    if state.commit is not None:
        return state.commit.version
    if state.order is not None:
        return state.order.version
    if state.ret is not None:
        return state.ret.version
    return 0
