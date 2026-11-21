"""The turn runner: durable state around the controller, and the only writer.

One customer message, in order:

1. In one transaction under the conversation row lock: create the conversation if
   new, store the message once per inbound id (a redelivery inserts nothing), read
   the inbound high-water mark, the saved state and the takeover flag.
2. A message this state already answered is a duplicate: nothing runs.
3. A conversation in takeover runs no flow and no model call.
4. A saved commit intent is resumed first (``engine.commit``): the same input,
   the confirming turn's mark; a retry of the confirming message ends there, even
   under the takeover its own handoff set. An unknown result keeps the intent and
   leaves the message unanswered for the job's retry, up to
   ``MAX_COMMIT_ATTEMPTS``, then staff get it; more than ``MAX_ABORTS`` aborted
   writes go to staff as well. A resume that opened a ticket ends the run: the
   newer message belongs to staff. An escalation whose own handoff fails keeps
   the intent for the next retry.
5. The controller runs the turn through ``TurnGraph`` with the turn's own
   ``ToolContext``.
6. A flow's ``CommitRequest`` goes through the commit points: intent saved, write
   tool, handoff, then the final save.
7. The final save is a compare-and-set on ``state_version`` and stores the reply;
   a concurrent writer raises ``StateConflict`` and nothing is overwritten.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Literal, Protocol, assert_never

import structlog
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.conversations import (
    conversation_id_for,
    customer_history,
    insert_inbound,
    insert_reply,
    locked_conversation,
    save_state,
)
from fashioncs.db.operations import (
    conversation_for_update,
    failed_handoff_takeover,
    inbound_high_water_mark,
)
from fashioncs.engine.commit import CommitResult, build_intent, escalate, execute
from fashioncs.engine.controller import Controller, TurnInput, TurnOutcome
from fashioncs.engine.drafts import MAX_ABORTS, CommitKind
from fashioncs.engine.gateway import (
    RegistryTools,
    RegistryWrites,
    ToolGateway,
    TurnCache,
    WriteGateway,
)
from fashioncs.engine.graph import TurnGraph
from fashioncs.engine.memory import Memory, Pending
from fashioncs.engine.render import Ask, AskKind, Segment, render
from fashioncs.engine.routing import Flow
from fashioncs.engine.state import (
    CommitIntent,
    ConversationState,
    decode,
    draft_version,
    encode,
    state_of,
)
from fashioncs.engine.understanding import Entities, Language, Understanding
from fashioncs.engine.write_claims import ComplaintHandedOff, StaffWillHelp
from fashioncs.engine.write_flows import STATEFUL
from fashioncs.knowledge.normalize import Teencode
from fashioncs.llm.port import LLMClient, Message
from fashioncs.tools.base import ToolContext, VerifiedCaller
from fashioncs.tools.handoff import HandoffInput, HandoffReason

log = structlog.get_logger(__name__)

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


class Contexts(Protocol):
    def __call__(self, conversation_id: str, inbound_hwm: int) -> ToolContext: ...


@dataclass(frozen=True, slots=True)
class Inbound:
    caller: VerifiedCaller
    inbound_id: str
    text: str
    image_present: bool = False


RunKind = Literal["replied", "silent", "duplicate", "takeover", "unavailable"]


@dataclass(frozen=True, slots=True)
class RunOutcome:
    kind: RunKind
    conversation_id: str
    reply: str | None = None
    turn: TurnOutcome | None = None
    commit: CommitResult | None = None


@dataclass(frozen=True, slots=True)
class _Loaded:
    conversation_id: str
    seq: int
    hwm: int
    version: int
    state: ConversationState
    takeover: bool
    history: tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class _Saved:
    version: int
    sent: bool  # False: the reply was withheld (staff took the chat meanwhile)


@dataclass(frozen=True, slots=True)
class _Step:
    """What a run leads to: the next memory, what to say, the intent to keep."""

    memory: Memory
    segments: tuple[Segment, ...] = ()
    keep: CommitIntent | None = None
    commit: CommitResult | None = None
    advance: bool = True  # False: the job's retry must see this message again


def _without_draft(memory: Memory, kind: CommitKind) -> Memory:
    if kind == "draft_order":
        return replace(memory, order=None, pending=None)
    if kind == "return_request":
        return replace(memory, ret=None, pending=None)
    if kind == "handoff":
        return replace(memory, pending=None)
    assert_never(kind)


def _after_abort(memory: Memory, intent: CommitIntent) -> Memory:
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


def _aborts(memory: Memory, kind: CommitKind) -> int:
    if kind == "handoff":  # pragma: no cover - a handoff never aborts
        return 0
    draft = memory.order if kind == "draft_order" else memory.ret
    return draft.aborts if draft is not None else 0


def _neutral(language: Language) -> Understanding:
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


def _expired(state: ConversationState, updated_at: datetime, now: datetime) -> bool:
    has_draft = state.order is not None or state.ret is not None
    return has_draft and now - updated_at > DRAFT_TTL


@dataclass
class TurnRunner:
    llm: LLMClient
    teencode: Teencode
    sessions: async_sessionmaker[AsyncSession]
    contexts: Contexts
    clock: Callable[[], datetime]
    reads: Callable[[ToolContext], ToolGateway] = RegistryTools
    writes: Callable[[ToolContext], WriteGateway] = RegistryWrites

    async def handle(self, inbound: Inbound) -> RunOutcome:
        loaded = await self._load(inbound)
        state, conv = loaded.state, loaded.conversation_id
        if state.handled_seq >= loaded.seq:
            return RunOutcome("duplicate", conv)
        memory, intent = state.memory(), state.commit
        tools = self.reads(self.contexts(conv, loaded.hwm))
        if intent is not None and intent.inbound_seq == loaded.seq:
            # The confirming message again (a retry): finish its write, nothing else.
            step = await self._resume(loaded, intent, memory, tools)
            return await self._finish(loaded, loaded.version, step, intent.language)
        if loaded.takeover:
            # Staff have the conversation: no flow, no model call.
            done = state.model_copy(update={"handled_seq": loaded.seq})
            await self._save(loaded, done, loaded.version)
            return RunOutcome("takeover", conv)
        prefix: tuple[Segment, ...] = ()
        if intent is not None:
            step = await self._resume(loaded, intent, memory, None)
            handed_off = step.commit is not None and step.commit.handed_off
            # Still unknown: nothing else runs yet. Handed to staff: the newer
            # message is theirs, the bot only says what happened to the write.
            if step.keep is not None or handed_off:
                return await self._finish(loaded, loaded.version, step, intent.language)
            memory, prefix = step.memory, step.segments
        controller = Controller(llm=self.llm, tools=tools, teencode=self.teencode)
        turn = TurnInput(inbound.text, inbound.image_present, loaded.history)
        outcome = await TurnGraph(controller).handle(turn, memory)
        u = outcome.understanding
        # A bare "ok" does not switch the conversation's language.
        language = state.language if u.affirmation is not None else u.language
        if outcome.commit is None:
            step = _Step(outcome.memory, (*prefix, *outcome.segments))
            return await self._finish(loaded, loaded.version, step, language, outcome)
        return await self._commit_now(loaded, outcome, prefix, tools, language)

    # --- steps -------------------------------------------------------------------

    async def _load(self, inbound: Inbound) -> _Loaded:
        caller = inbound.caller
        sender = (caller.channel, caller.page_id, caller.channel_user_id)
        conv = conversation_id_for(*sender)
        now = self.clock()
        async with self.sessions.begin() as session:
            row = await locked_conversation(session, conv, sender, now)
            stored = await insert_inbound(
                session, conv, inbound.inbound_id, inbound.text, now
            )
            hwm = await inbound_high_water_mark(session, conv)
            texts = await customer_history(session, conv, stored.seq, HISTORY_TURNS)
            state = decode(row.state)
            if _expired(state, row.updated_at, now):
                state = state.model_copy(
                    update={
                        "order": None,
                        "ret": None,
                        "pending_flows": (),
                        "pending_ask": None,
                    }
                )
            loaded = _Loaded(
                conversation_id=conv,
                seq=stored.seq,
                hwm=hwm,
                version=row.state_version,
                state=state,
                takeover=row.takeover,
                history=tuple(Message("user", t) for t in texts),
            )
        return loaded

    async def _save(
        self,
        loaded: _Loaded,
        state: ConversationState,
        expected: int,
        reply: str | None = None,
        own_handoff: bool = False,
    ) -> _Saved:
        """Save the state, and record the reply unless staff took the chat meanwhile.

        The takeover is read again here, with the row locked, right before the
        reply is recorded: staff who took the conversation while this turn ran
        win, and the state saved then asks nothing the customer will not see.
        The turn's own handoff is the one exemption: its acknowledgement goes out.
        """
        async with self.sessions.begin() as session:
            sent = reply is not None
            if sent:
                row = await conversation_for_update(session, loaded.conversation_id)
                # Exempt only a takeover this turn's own handoff made and no staff
                # member has taken since: once staff hold the chat, silence.
                ours = own_handoff and row is not None and row.takeover_by is None
                if row is not None and row.takeover and not ours:
                    log.info("reply_suppressed", reason="takeover")
                    sent = False
                    state = state.model_copy(
                        update={"pending_flows": (), "pending_ask": None}
                    )
            saved = await save_state(
                session,
                loaded.conversation_id,
                encode(state),
                expected,
                draft_version(state),
                self.clock(),
            )
            if not saved:
                raise StateConflict(loaded.conversation_id)
            if sent and reply is not None:
                await insert_reply(session, loaded.conversation_id, reply, self.clock())
        return _Saved(expected + 1, sent)

    def _writes(self, loaded: _Loaded, intent: CommitIntent) -> WriteGateway:
        # Always the confirming turn's mark: a newer message must abort the write.
        return self.writes(self.contexts(loaded.conversation_id, intent.inbound_hwm))

    async def _resume(
        self,
        loaded: _Loaded,
        intent: CommitIntent,
        memory: Memory,
        tools: ToolGateway | None,
    ) -> _Step:
        """A saved intent first; ``tools`` given: show the draft again on an abort."""
        log.info("commit_resume", kind=intent.kind, attempts=intent.attempts)
        writes = self._writes(loaded, intent)
        result = await execute(writes, loaded.conversation_id, intent)
        if result.status == "done":
            return _Step(
                _without_draft(memory, intent.kind), result.segments, None, result
            )
        if result.status == "aborted":
            return await self._aborted(
                loaded, intent, memory, result, writes, tools, _neutral(intent.language)
            )
        if result.status == "rejected":  # a handoff refused for good
            return await self._without_ticket(loaded, intent, memory)
        attempts = intent.attempts + 1
        if attempts < MAX_COMMIT_ATTEMPTS:
            kept = intent.model_copy(update={"attempts": attempts})
            return _Step(memory, (), kept, result, advance=False)
        if intent.kind == "handoff":  # still failing: staff take it without one
            return await self._without_ticket(loaded, intent, memory)
        gave_up = await escalate(writes, loaded.conversation_id, intent, "attempts")
        if gave_up.status != "done":  # not even staff reached: keep it, retry later
            kept = intent.model_copy(update={"attempts": attempts})
            return _Step(memory, (), kept, gave_up, advance=False)
        return _Step(
            _without_draft(memory, intent.kind), gave_up.segments, None, gave_up
        )

    async def _without_ticket(
        self, loaded: _Loaded, intent: CommitIntent, memory: Memory
    ) -> _Step:
        """The handoff could not be written: take the chat and alert staff (once)."""
        async with self.sessions.begin() as session:
            await failed_handoff_takeover(
                session, loaded.conversation_id, intent.inbound_seq, self.clock()
            )
        log.warning("handoff_without_ticket", attempts=intent.attempts)
        reason = HandoffInput.model_validate(intent.payload).reason_code
        complaint = reason is HandoffReason.COMPLAINT
        ack: Segment = ComplaintHandedOff() if complaint else StaffWillHelp()
        result = CommitResult("done", (ack,), reason="no_ticket", handed_off=True)
        return _Step(_without_draft(memory, intent.kind), (ack,), None, result)

    async def _aborted(
        self,
        loaded: _Loaded,
        intent: CommitIntent,
        memory: Memory,
        result: CommitResult,
        writes: WriteGateway,
        tools: ToolGateway | None,
        u: Understanding,
    ) -> _Step:
        bumped = _after_abort(memory, intent)
        if _aborts(bumped, intent.kind) > MAX_ABORTS:
            gave_up = await escalate(writes, loaded.conversation_id, intent, "aborts")
            if gave_up.status != "done":  # the retry aborts and escalates again
                return _Step(memory, (), intent, gave_up, advance=False)
            return _Step(
                _without_draft(memory, intent.kind), gave_up.segments, None, gave_up
            )
        if tools is None:  # a newer message follows: it decides what comes next
            return _Step(bumped, (), None, result)
        shown, requoted = await self._requote(u, bumped, intent.kind, tools)
        return _Step(requoted, shown, None, result)

    async def _requote(
        self, u: Understanding, memory: Memory, kind: CommitKind, tools: ToolGateway
    ) -> tuple[tuple[Segment, ...], Memory]:
        """Show the draft again, freshly quoted, after an aborted write."""
        flow = FLOW_OF_KIND[kind]
        neutral = replace(u, entities=Entities(), affirmation=None, names_product=False)
        result = await STATEFUL[flow](neutral, TurnCache(tools), memory)
        asks = [s for s in result.segments if isinstance(s, Ask)]
        pending = Pending(flows=(flow.value,), ask=asks[0].kind.value) if asks else None
        updated = replace(
            memory,
            order=result.order or memory.order,
            ret=result.ret or memory.ret,
            pending=pending,
        )
        return result.segments, updated

    async def _commit_now(
        self,
        loaded: _Loaded,
        outcome: TurnOutcome,
        prefix: tuple[Segment, ...],
        tools: ToolGateway,
        language: Language,
    ) -> RunOutcome:
        request = outcome.commit
        if request is None:  # pragma: no cover - the caller checked
            raise ValueError("nothing to commit")
        said = (*prefix, *outcome.segments)
        try:
            # The mark is this message's own seq: a newer message already stored
            # (this one is a redelivery) makes the write abort.
            intent = build_intent(
                request, loaded.conversation_id, loaded.seq, loaded.seq
            ).model_copy(update={"language": language})
        except ValidationError as exc:
            log.warning("commit_invalid", kind=request.kind, errors=exc.error_count())
            step = _Step(outcome.memory, (*said, Ask(AskKind.ORDER_CHANGE)))
            return await self._finish(loaded, loaded.version, step, language, outcome)
        # Commit point 1: the intent is durable before the write tool runs.
        pending_state = state_of(
            outcome.memory,
            commit=intent,
            handled_seq=loaded.state.handled_seq,
            language=language,
        )
        version = (await self._save(loaded, pending_state, loaded.version)).version
        writes = self._writes(loaded, intent)
        result = await execute(writes, loaded.conversation_id, intent)
        if result.status == "done":
            memory = _without_draft(outcome.memory, intent.kind)
            step = _Step(memory, (*said, *result.segments), None, result)
        elif result.status == "rejected":  # a handoff refused for good
            fallback = await self._without_ticket(loaded, intent, outcome.memory)
            step = replace(fallback, segments=(*said, *fallback.segments))
        elif result.status == "aborted":
            aborted = await self._aborted(
                loaded,
                intent,
                outcome.memory,
                result,
                writes,
                tools,
                outcome.understanding,
            )
            step = replace(aborted, segments=(*said, *aborted.segments))
        else:  # the first attempt counts towards MAX_COMMIT_ATTEMPTS
            kept = intent.model_copy(update={"attempts": 1})
            step = _Step(outcome.memory, said, kept, result, advance=False)
        return await self._finish(loaded, version, step, language, outcome)

    async def _finish(
        self,
        loaded: _Loaded,
        version: int,
        step: _Step,
        language: Language,
        turn: TurnOutcome | None = None,
    ) -> RunOutcome:
        reply = (
            render(step.segments, step.memory.register, language)
            if step.segments
            else None
        )
        handled = loaded.seq if step.advance else loaded.state.handled_seq
        final = state_of(
            step.memory, commit=step.keep, handled_seq=handled, language=language
        )
        own_handoff = step.commit is not None and step.commit.handed_off
        saved = await self._save(loaded, final, version, reply, own_handoff)
        if reply is not None and not saved.sent:
            # A write this turn made stays made; staff see it on their side.
            log.warning(
                "reply_withheld", commit=step.commit.status if step.commit else None
            )
            conv = loaded.conversation_id
            return RunOutcome("takeover", conv, None, turn, step.commit)
        if step.keep is not None and reply is None:
            kind: RunKind = "unavailable"
        else:
            kind = "replied" if reply is not None else "silent"
        return RunOutcome(kind, loaded.conversation_id, reply, turn, step.commit)
