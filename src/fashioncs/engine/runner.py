"""The turn runner: durable state around the controller, and the only writer.

One customer message, in order:

1. In one transaction under the conversation row lock: create the conversation if
   new, store the message once per inbound id (a redelivery inserts nothing), read
   the inbound high-water mark, the saved state and the takeover flag.
2. A message this state already answered is a duplicate: nothing runs.
   With the kill switch on (``bot_switches``), nothing else runs either.
3. A conversation in takeover runs no flow and no model call.
3a. The pre-guards (``guards.pre``): the 24-hour window, abuse, the rate limit,
   VIP routing and the injection heuristic. One that stops the turn silences it,
   sends a fixed template or hands off, with no model call; every one advances
   ``handled_seq`` and leaves a saved commit intent as it is.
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
   a concurrent writer raises ``StateConflict`` and nothing is overwritten. Right
   before the reply is recorded the send conditions are read again: the 24-hour
   window, the kill switch and the takeover.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal, Protocol, assert_never

import structlog
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import get_settings
from fashioncs.db.conversations import (
    conversation_id_for,
    customer_history,
    insert_inbound,
    insert_reply,
    locked_conversation,
    save_state,
)
from fashioncs.db.guards import (
    Guard,
    GuardAction,
    bot_disabled,
    newest_customer_at,
    record_guard,
)
from fashioncs.db.operations import (
    TAKEOVER_GUARD,
    AlertCap,
    AlertKind,
    NewAlert,
    add_alert,
    conversation_for_update,
    failed_handoff_takeover,
    inbound_high_water_mark,
    set_takeover,
)
from fashioncs.engine.commit import CommitResult, build_intent, escalate, execute
from fashioncs.engine.controller import Controller, TurnInput, TurnOutcome
from fashioncs.engine.drafts import MAX_ABORTS, CommitKind, CommitRequest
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
from fashioncs.engine.write_claims import (
    AbuseWarning,
    ComplaintHandedOff,
    InjectionRedirect,
    RateNotice,
    StaffWillHelp,
    VipGreeting,
)
from fashioncs.engine.write_flows import STATEFUL
from fashioncs.guards.facts import load_facts
from fashioncs.guards.handoffs import vip_request, window_ticket
from fashioncs.guards.pre import (
    Fired,
    GuardFacts,
    GuardLimits,
    evaluate,
    window_open,
)
from fashioncs.knowledge.normalize import Teencode
from fashioncs.llm.port import LLMClient, Message
from fashioncs.tools.base import Err, ToolContext, VerifiedCaller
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


RunKind = Literal[
    "replied", "silent", "duplicate", "takeover", "unavailable", "guarded"
]


@dataclass(frozen=True, slots=True)
class RunOutcome:
    kind: RunKind
    conversation_id: str
    reply: str | None = None
    turn: TurnOutcome | None = None
    commit: CommitResult | None = None
    guard: Guard | None = None  # the pre-guard or send condition that fired


@dataclass(frozen=True, slots=True)
class _Loaded:
    conversation_id: str
    page_id: str
    seq: int
    hwm: int
    version: int
    state: ConversationState
    takeover: bool
    disabled: bool  # the kill switch, globally or for this page
    newest_customer_at: datetime  # the 24-hour window's anchor (receive time)
    history: tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class _Saved:
    version: int
    sent: bool  # False: the reply was withheld (staff took the chat meanwhile)
    killed: bool = False  # withheld by the kill switch rather than a takeover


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
    limits: GuardLimits = field(
        default_factory=lambda: GuardLimits.from_settings(get_settings())
    )

    async def handle(self, inbound: Inbound) -> RunOutcome:
        cap = self.limits.scan_max_chars
        if len(inbound.text) > cap:
            # One text for everyone: the guards, the stored turn and the model.
            log.info("inbound_truncated", length=len(inbound.text), kept=cap)
            inbound = replace(inbound, text=inbound.text[:cap])
        loaded = await self._load(inbound)
        state, conv = loaded.state, loaded.conversation_id
        memory, intent = state.memory(), state.commit
        # The job's retry of a confirming message always reaches its saved write,
        # even after a newer message was handled (a guard, a takeover): otherwise
        # the intent would wait for yet another message.
        confirming = intent is not None and intent.inbound_seq == loaded.seq
        if state.handled_seq >= loaded.seq and not confirming:
            return RunOutcome("duplicate", conv)
        if loaded.disabled:
            # The kill switch: silent, even for a confirmed write (it waits).
            killed = Fired(Guard.KILL_SWITCH, GuardAction.SILENCE)
            return await self._quiet(loaded, killed)
        ctx = self.contexts(conv, loaded.hwm)
        tools = self.reads(ctx)
        if intent is not None and confirming:
            # The confirming message again (a retry): finish its write, nothing else.
            step = await self._resume(loaded, intent, memory, tools)
            return await self._finish(loaded, loaded.version, step, intent.language)
        if loaded.takeover:
            # Staff have the conversation: no flow, no model call.
            done = state.model_copy(update={"handled_seq": loaded.seq})
            await self._save(loaded, done, loaded.version)
            return RunOutcome("takeover", conv)
        now = self.clock()
        facts = await load_facts(
            self.sessions,
            ctx,
            loaded.seq,
            loaded.newest_customer_at,
            loaded.state.commit is not None,
            self.limits,
            now,
        )
        recent = tuple(m.content for m in loaded.history)
        fired = evaluate(inbound.text, facts, self.limits, now, recent)
        if fired is not None and fired.stops:
            return await self._guarded(loaded, fired, facts, memory, tools)
        if fired is not None:  # injection, ``log`` or ``warn``: the turn runs
            await self._record(loaded, fired)
        flagged = fired is not None and fired.action is GuardAction.FLAG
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
        turn = TurnInput(
            inbound.text, inbound.image_present, loaded.history, injection_flag=flagged
        )
        outcome = await TurnGraph(controller).handle(turn, memory)
        u = outcome.understanding
        # A bare "ok" does not switch the conversation's language.
        language = state.language if u.affirmation is not None else u.language
        if outcome.commit is None:
            step = _Step(outcome.memory, (*prefix, *outcome.segments))
            return await self._finish(loaded, loaded.version, step, language, outcome)
        return await self._commit_now(
            loaded,
            outcome.memory,
            outcome.commit,
            (*prefix, *outcome.segments),
            tools,
            language,
            outcome.understanding,
            outcome,
        )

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
            newest = await newest_customer_at(session, conv)
            disabled = await bot_disabled(session, caller.page_id)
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
                page_id=caller.page_id,
                seq=stored.seq,
                hwm=hwm,
                version=row.state_version,
                state=state,
                takeover=row.takeover,
                disabled=disabled,
                newest_customer_at=newest or now,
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

        The takeover and the kill switch are read again here, with the row
        locked, right before the reply is recorded: staff who took the
        conversation while this turn ran win, and the state saved then asks
        nothing the customer will not see. The turn's own handoff is the one
        exemption from the takeover (its acknowledgement goes out), never from
        the kill switch.
        """
        killed = False
        async with self.sessions.begin() as session:
            sent = reply is not None
            if sent:
                row = await conversation_for_update(session, loaded.conversation_id)
                # Exempt only a takeover this turn's own handoff made and no staff
                # member has taken since: once staff hold the chat, silence.
                ours = own_handoff and row is not None and row.takeover_by is None
                taken = row is not None and row.takeover and not ours
                killed = await bot_disabled(session, loaded.page_id)
                if taken or killed:
                    reason = "kill_switch" if killed else "takeover"
                    log.info("reply_suppressed", reason=reason)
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
        return _Saved(expected + 1, sent, killed)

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
                session,
                loaded.conversation_id,
                intent.inbound_seq,
                self.clock(),
                self._alert_cap(loaded),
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
        memory: Memory,
        request: CommitRequest,
        said: tuple[Segment, ...],
        tools: ToolGateway,
        language: Language,
        u: Understanding,
        outcome: TurnOutcome | None = None,
    ) -> RunOutcome:
        """A flow's (or the VIP guard's) write through the commit points."""
        try:
            # The mark is this message's own seq: a newer message already stored
            # (this one is a redelivery) makes the write abort.
            intent = build_intent(
                request, loaded.conversation_id, loaded.seq, loaded.seq
            ).model_copy(update={"language": language})
        except ValidationError as exc:
            log.warning("commit_invalid", kind=request.kind, errors=exc.error_count())
            step = _Step(memory, (*said, Ask(AskKind.ORDER_CHANGE)))
            return await self._finish(loaded, loaded.version, step, language, outcome)
        # Commit point 1: the intent is durable before the write tool runs.
        pending_state = state_of(
            memory,
            commit=intent,
            handled_seq=loaded.state.handled_seq,
            language=language,
        )
        version = (await self._save(loaded, pending_state, loaded.version)).version
        writes = self._writes(loaded, intent)
        result = await execute(writes, loaded.conversation_id, intent)
        if result.status == "done":
            after = _without_draft(memory, intent.kind)
            step = _Step(after, (*said, *result.segments), None, result)
        elif result.status == "rejected":  # a handoff refused for good
            fallback = await self._without_ticket(loaded, intent, memory)
            step = replace(fallback, segments=(*said, *fallback.segments))
        elif result.status == "aborted":
            aborted = await self._aborted(
                loaded, intent, memory, result, writes, tools, u
            )
            step = replace(aborted, segments=(*said, *aborted.segments))
        else:  # the first attempt counts towards MAX_COMMIT_ATTEMPTS
            kept = intent.model_copy(update={"attempts": 1})
            step = _Step(memory, said, kept, result, advance=False)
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
        before = loaded.state.handled_seq
        # Never backwards: a confirming message retried after newer ones.
        handled = max(loaded.seq, before) if step.advance else before
        final = state_of(
            step.memory, commit=step.keep, handled_seq=handled, language=language
        )
        own_handoff = step.commit is not None and step.commit.handed_off
        if reply is not None and not self._window_open(loaded):
            # Too late to answer on the platform: nothing is sent, not even this
            # turn's own handoff acknowledgement; staff get a ticket (or have one).
            if not own_handoff:
                await self._window_handoff(loaded)
            log.warning("reply_withheld", reason="window")
            quiet = final.model_copy(update={"pending_flows": (), "pending_ask": None})
            await self._save(loaded, quiet, version)
            conv = loaded.conversation_id
            return RunOutcome("guarded", conv, None, turn, step.commit, Guard.WINDOW)
        saved = await self._save(loaded, final, version, reply, own_handoff)
        if reply is not None and not saved.sent:
            # A write this turn made stays made; staff see it on their side.
            log.warning(
                "reply_withheld", commit=step.commit.status if step.commit else None
            )
            conv = loaded.conversation_id
            if saved.killed:
                guard = Guard.KILL_SWITCH
                return RunOutcome("guarded", conv, None, turn, step.commit, guard)
            return RunOutcome("takeover", conv, None, turn, step.commit)
        if step.keep is not None and reply is None:
            kind: RunKind = "unavailable"
        else:
            kind = "replied" if reply is not None else "silent"
        return RunOutcome(kind, loaded.conversation_id, reply, turn, step.commit)

    # --- pre-guards --------------------------------------------------------------

    def _alert_cap(self, loaded: _Loaded) -> AlertCap:
        """The same budgets the turn's tools use (one source per turn)."""
        ctx = self.contexts(loaded.conversation_id, loaded.hwm)
        return ctx.limits.alert_cap()

    def _window_open(self, loaded: _Loaded) -> bool:
        return window_open(loaded.newest_customer_at, self.clock(), self.limits.window)

    async def _record(self, loaded: _Loaded, fired: Fired) -> None:
        """The guard's row and its side effects, in one transaction.

        An abuse escalation takes the chat (source ``guard``) and raises one
        ``abuse_flagged`` alert; the first message over the rate limit raises one
        ``rate_limited`` alert. A redelivery finds its row and raises nothing,
        but still takes the chat: a crash before this commit left nothing done.
        """
        now, conv = self.clock(), loaded.conversation_id
        async with self.sessions.begin() as session:
            if fired.guard is Guard.ABUSE and fired.escalate:
                # The conversation row lock first, the page alert lock last.
                await conversation_for_update(session, conv)
            new = await record_guard(
                session,
                conv,
                loaded.page_id,
                loaded.seq,
                fired.guard,
                fired.action,
                now,
            )
            alert: AlertKind | None = None
            if fired.guard is Guard.ABUSE and fired.escalate:
                await set_takeover(session, conv, now, loaded.seq, TAKEOVER_GUARD)
                alert = AlertKind.ABUSE_FLAGGED
            elif fired.guard is Guard.RATE_LIMIT and fired.escalate:
                alert = AlertKind.RATE_LIMITED
            if alert is not None and new:
                raised = NewAlert(
                    alert, conv, conv, loaded.page_id, failures=loaded.seq
                )
                await add_alert(session, raised, now, self._alert_cap(loaded))
        log.info(
            "guard_fired",
            guard=fired.guard.value,
            action=fired.action.value,
            conversation_id=conv,
            inbound_seq=loaded.seq,
            new=new,
        )

    async def _quiet(self, loaded: _Loaded, fired: Fired) -> RunOutcome:
        """The message is handled with nothing said; a saved intent stays."""
        await self._record(loaded, fired)
        handled = max(loaded.seq, loaded.state.handled_seq)
        done = loaded.state.model_copy(update={"handled_seq": handled})
        await self._save(loaded, done, loaded.version)
        return RunOutcome("guarded", loaded.conversation_id, guard=fired.guard)

    async def _guarded(
        self,
        loaded: _Loaded,
        fired: Fired,
        facts: GuardFacts,
        memory: Memory,
        tools: ToolGateway,
    ) -> RunOutcome:
        """Run a pre-guard that stops the turn: no model call from here on."""
        language = loaded.state.language
        if fired.guard is Guard.VIP and facts.vip is not None:
            await self._record(loaded, fired)
            outcome = await self._commit_now(
                loaded,
                memory,
                vip_request(facts.vip),
                (VipGreeting(),),
                tools,
                language,
                _neutral(language),
            )
            return replace(outcome, guard=Guard.VIP)
        if fired.guard is Guard.WINDOW:
            await self._window_handoff(loaded)
            return await self._quiet(loaded, fired)
        if fired.action is not GuardAction.TEMPLATE:
            return await self._quiet(loaded, fired)
        await self._record(loaded, fired)
        notices: dict[Guard, Segment] = {
            Guard.ABUSE: AbuseWarning(),
            Guard.RATE_LIMIT: RateNotice(),
            Guard.INJECTION: InjectionRedirect(),
        }
        notice = notices[fired.guard]
        # The saved intent and any pending question stay as they are.
        step = _Step(memory, (notice,), keep=loaded.state.commit)
        outcome = await self._finish(loaded, loaded.version, step, language)
        return replace(outcome, guard=outcome.guard or fired.guard)

    async def _window_handoff(self, loaded: _Loaded) -> None:
        """A ticket for staff, who may still answer (human-agent tag)."""
        conv = loaded.conversation_id
        writes = self.writes(self.contexts(conv, loaded.hwm))
        made = await writes.handoff_to_staff(window_ticket(conv, loaded.hwm))
        if isinstance(made, Err):  # no ticket: take the chat and alert anyway
            log.warning("window_handoff_failed", code=made.code.value)
            async with self.sessions.begin() as session:
                await failed_handoff_takeover(
                    session, conv, loaded.seq, self.clock(), self._alert_cap(loaded)
                )
