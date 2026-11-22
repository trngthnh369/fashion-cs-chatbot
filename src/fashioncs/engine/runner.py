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
from typing import Literal

import structlog
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import get_settings
from fashioncs.db.budget import BudgetRefused, consume_turn, window_start
from fashioncs.db.conversations import (
    conversation_id_for,
    customer_burst,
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
)
from fashioncs.db.operations import (
    AlertKind,
    conversation_for_update,
    failed_handoff_takeover,
    inbound_high_water_mark,
)
from fashioncs.db.outbox import insert_outbound
from fashioncs.engine.commit import CommitResult, build_intent, escalate, execute
from fashioncs.engine.commit_steps import CommitSteps
from fashioncs.engine.controller import Controller, TurnInput, TurnOutcome
from fashioncs.engine.drafts import CommitRequest
from fashioncs.engine.gateway import (
    RegistryTools,
    RegistryWrites,
    ToolGateway,
    WriteGateway,
)
from fashioncs.engine.graph import TurnGraph
from fashioncs.engine.llm_outcome import reaction
from fashioncs.engine.memory import Memory
from fashioncs.engine.reactions import budget_alert, cap_ticket_back, page_alert
from fashioncs.engine.render import Ask, AskKind, Segment, render
from fashioncs.engine.run_types import (
    HISTORY_TURNS,
    Contexts,
    Inbound,
    Loaded,
    RunKind,
    RunOutcome,
    Saved,
    StateConflict,
    Step,
    expired,
    neutral,
    without_draft,
)
from fashioncs.engine.state import (
    ConversationState,
    decode,
    draft_version,
    encode,
    state_of,
)
from fashioncs.engine.understanding import (
    Language,
    Understanding,
    certain_language,
    mode_of,
)
from fashioncs.engine.write_claims import (
    AbuseWarning,
    InjectionRedirect,
    RateNotice,
    ShopWillReply,
    StaffWillHelp,
    VipGreeting,
)
from fashioncs.engine.write_gate import Breaker
from fashioncs.guards.facts import load_facts
from fashioncs.guards.handoffs import stopped_request, vip_request, window_ticket
from fashioncs.guards.pre import (
    Fired,
    GuardFacts,
    GuardLimits,
    evaluate,
    window_open,
)
from fashioncs.guards.record import record_fired
from fashioncs.knowledge.normalize import Teencode
from fashioncs.llm.budget import GLOBAL_SCOPE, BudgetedLLM, BudgetLimits, TurnVerdict
from fashioncs.llm.port import LLMClient, Message
from fashioncs.llm.pricing import PriceTable, load_prices
from fashioncs.tools.base import Err, ToolContext
from fashioncs.tools.handoff import HandoffReason

log = structlog.get_logger(__name__)

# Re-exported: callers and tests import these from the runner.
__all__ = ["Inbound", "RunOutcome", "StateConflict", "TurnRunner"]


@dataclass
class TurnRunner(CommitSteps):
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
    budget: BudgetLimits = field(
        default_factory=lambda: BudgetLimits.from_settings(get_settings())
    )
    prices: PriceTable = field(
        default_factory=lambda: load_prices(get_settings().prices_path)
    )

    # A held write is retried this often, and handed to staff after the bound.
    held_retry: timedelta = field(
        default_factory=lambda: timedelta(seconds=get_settings().held_retry_seconds)
    )
    held_bound: timedelta = field(
        default_factory=lambda: timedelta(minutes=get_settings().held_write_max_minutes)
    )

    # The write gate's breaker. ``"llm"``: the model client itself when it is one
    # (``FallbackLLM``), logged loudly when it is not; ``None``: none, on purpose.
    breaker: Breaker | Literal["llm"] | None = "llm"

    def __post_init__(self) -> None:
        # An unpriced model cannot be bounded: refuse to start, never guess.
        self.budget.check_priced(self.prices)
        if self.breaker == "llm":
            found = self.llm if isinstance(self.llm, Breaker) else None
            if found is None:
                log.warning(
                    "write_gate_without_breaker", client=type(self.llm).__name__
                )
            self.breaker = found

    async def handle(self, inbound: Inbound) -> RunOutcome:
        inbound, original = self._cut(inbound)
        loaded = await self._load(inbound, original)
        # One turn answers the whole burst: the guards and the model read it all.
        inbound = replace(inbound, text=loaded.text)
        state, conv = loaded.state, loaded.conversation_id
        memory, intent = state.memory(), state.commit
        # The job's retry of a confirming message always reaches its saved write,
        # even after a newer message was handled (a guard, a takeover): otherwise
        # the intent would wait for yet another message.
        confirming = intent is not None and intent.inbound_seq == loaded.seq
        if state.handled_seq >= loaded.seq and not confirming:
            return RunOutcome("duplicate", conv)
        if loaded.disabled:
            # The kill switch: silent, even for a confirmed write. It waits up to
            # the held-write bound, then goes to staff with nothing said.
            if intent is not None and self._overdue(intent):
                loaded = await self._hand_over(loaded, intent)
            killed = Fired(Guard.KILL_SWITCH, GuardAction.SILENCE)
            return await self._quiet(loaded, killed)
        ctx = self.contexts(conv, loaded.hwm, loaded.caller)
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
        guarded = await self._pre_guards(loaded, inbound, ctx, memory, tools)
        if isinstance(guarded, RunOutcome):
            return guarded
        prefix: tuple[Segment, ...] = ()
        if intent is not None:
            step = await self._resume(loaded, intent, memory, None)
            handed_off = step.commit is not None and step.commit.handed_off
            # Still unknown: nothing else runs yet. Handed to staff: the newer
            # message is theirs, the bot only says what happened to the write.
            if step.keep is not None or handed_off:
                said_in = self._language_of(inbound.text, intent.language)
                return await self._finish(loaded, loaded.version, step, said_in)
            memory, prefix = step.memory, step.segments
        # A resumed intent may have written: a newer message no longer restarts
        # this turn (it is the next one), so nothing that happened is repeated.
        fresh = intent is None
        return await self._model_turn(
            loaded, inbound, memory, prefix, tools, guarded, supersede=fresh
        )

    async def abandon_write(self, inbound: Inbound) -> RunOutcome:
        """The worker's held-write ceiling: the saved write goes to staff.

        The customer was told it would be confirmed later, so this is never
        silent. A handoff with a ticket, and the staff acknowledgement unless the
        kill switch or a takeover keeps the bot quiet. Without a ticket, the
        chat is taken and staff are alerted (``handoff_failed``, never capped).
        The intent is dropped either way: staff own the request now.
        """
        inbound, original = self._cut(inbound)
        loaded = await self._load(inbound, original)
        state, conv = loaded.state, loaded.conversation_id
        intent = state.commit
        if intent is None:  # settled since the last retry
            return RunOutcome("duplicate", conv)
        gave_up = await escalate(
            self._writes(loaded, intent), conv, intent, "held_ceiling"
        )
        memory = without_draft(state.memory(), intent.kind)
        if gave_up.status == "done":
            step = Step(memory, gave_up.segments, None, gave_up)
            return await self._finish(loaded, loaded.version, step, intent.language)
        log.warning("held_ceiling_without_ticket", kind=intent.kind)
        async with self.sessions.begin() as session:
            if loaded.fence is not None:  # never a takeover by a job that lost it
                await loaded.fence.check(session, False)
            await failed_handoff_takeover(
                session, conv, loaded.seq, self.clock(), self._alert_cap(loaded)
            )
        return await self._finish(loaded, loaded.version, Step(memory), intent.language)

    def _cut(self, inbound: Inbound) -> tuple[Inbound, int | None]:
        """One text for the guards, the stored turn and the model.

        The stored turn keeps the original length so staff can see it was cut.
        """
        text, length = self._cut_text(inbound.text)
        if length is None:
            return inbound, None
        return replace(inbound, text=text), length

    def _cut_text(self, text: str) -> tuple[str, int | None]:
        cap = self.limits.scan_max_chars
        if len(text) <= cap:
            return text, None
        log.info("inbound_truncated", length=len(text), kept=cap)
        return text[:cap], len(text)

    async def _pre_guards(
        self,
        loaded: Loaded,
        inbound: Inbound,
        ctx: ToolContext,
        memory: Memory,
        tools: ToolGateway,
    ) -> RunOutcome | bool:
        """The pre-guards: a stopped turn's outcome, or whether to flag the turn."""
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
        if fired is None:
            return False
        if fired.stops:
            return await self._guarded(loaded, fired, facts, memory, tools)
        await self._record(loaded, fired)  # injection, ``log`` or ``warn``: it runs
        return fired.action is GuardAction.FLAG

    async def _model_turn(
        self,
        loaded: Loaded,
        inbound: Inbound,
        memory: Memory,
        prefix: tuple[Segment, ...],
        tools: ToolGateway,
        flagged: bool,
        supersede: bool = True,
    ) -> RunOutcome:
        """The turn that reaches the model: its turn budget, then the controller."""
        state, conv = loaded.state, loaded.conversation_id
        scopes = self.budget.scopes(conv, loaded.page_id)
        try:
            # Keyed on the burst's first message: a rerun of a superseded burst
            # is the same turn, never a second one.
            await consume_turn(
                self.sessions, conv, loaded.first_seq, scopes, self.clock()
            )
        except BudgetRefused as exc:  # a page or global turn budget: the flood case
            # A saved intent was resumed before this: nothing is left to keep.
            step = Step(memory, (*prefix, ShopWillReply()))
            said_in = self._language_of(inbound.text, state.language)
            return await self._shared_budget(loaded, exc.scope, step, said_in)
        llm = BudgetedLLM(
            self.llm, self.sessions, scopes, self.prices, self.budget, self.clock
        )
        controller = Controller(llm=llm, tools=tools, teencode=self.teencode)
        turn = TurnInput(
            inbound.text, inbound.image_present, loaded.history, injection_flag=flagged
        )
        outcome = await TurnGraph(controller).handle(turn, memory)
        # Before anything this turn decided takes effect: a newer message means
        # the turn starts again with it (the model calls so far are wasted).
        await self._checkpoint(loaded, supersede=supersede)
        u = outcome.understanding
        # A bare "ok" does not switch the conversation's language. A message the
        # model never read switches it only where code can tell from the text.
        if u.affirmation is not None:
            language = state.language
        elif u.source == "fallback":
            language = self._language_of(inbound.text, state.language)
        else:
            language = u.language
        reacted = await self._react(
            loaded, llm.verdict, outcome, prefix, tools, language
        )
        if reacted is not None:
            return reacted
        if outcome.commit is None:
            step = Step(outcome.memory, (*prefix, *outcome.segments))
            return await self._finish(
                loaded, loaded.version, step, language, outcome, supersede=supersede
            )
        return await self._commit_now(
            loaded,
            outcome.memory,
            outcome.commit,
            (*prefix, *outcome.segments),
            tools,
            language,
            outcome.understanding,
            outcome,
            supersede=supersede,
        )

    # --- steps -------------------------------------------------------------------

    async def _load(self, inbound: Inbound, original: int | None = None) -> Loaded:
        caller = inbound.caller
        sender = (caller.channel, caller.page_id, caller.channel_user_id)
        conv = conversation_id_for(*sender)
        now = self.clock()
        async with self.sessions.begin() as session:
            row = await locked_conversation(session, conv, sender, now)
            for part in inbound.parts:  # the burst's earlier messages, in order
                cut, length = self._cut_text(part.text)
                await insert_inbound(session, conv, part.inbound_id, cut, now, length)
            stored = await insert_inbound(
                session, conv, inbound.inbound_id, inbound.text, now, original
            )
            hwm = await inbound_high_water_mark(session, conv)
            newest = await newest_customer_at(session, conv)
            disabled = await bot_disabled(session, caller.page_id)
            state = decode(row.state)
            # A saved intent's confirming message belongs to the intent: it is
            # never read again as a fresh "ok" in a later burst.
            confirmed = state.commit.inbound_seq if state.commit is not None else 0
            after = max(state.handled_seq, confirmed)
            burst = await customer_burst(session, conv, after, stored.seq)
            first_seq = burst[0][0] if burst else stored.seq
            text = self._burst_text([t for _, t in burst]) if burst else inbound.text
            texts = await customer_history(session, conv, first_seq, HISTORY_TURNS)
            if expired(state, row.updated_at, now):
                state = state.model_copy(
                    update={
                        "order": None,
                        "ret": None,
                        "pending_flows": (),
                        "pending_ask": None,
                    }
                )
            loaded = Loaded(
                conversation_id=conv,
                page_id=caller.page_id,
                channel=caller.channel,
                user_id=caller.channel_user_id,
                seq=stored.seq,
                hwm=hwm,
                version=row.state_version,
                state=state,
                takeover=row.takeover,
                disabled=disabled,
                newest_customer_at=newest or now,
                history=tuple(Message("user", t) for t in texts),
                text=text,
                first_seq=first_seq,
                fence=inbound.fence,
            )
        return loaded

    def _burst_text(self, texts: list[str]) -> str:
        """The burst as one message, cut to the scan cap from the newest end."""
        joined = "\n".join(t for t in texts if t)
        cap = self.limits.scan_max_chars
        return joined if len(joined) <= cap else joined[-cap:]

    async def _save(
        self,
        loaded: Loaded,
        state: ConversationState,
        expected: int,
        reply: str | None = None,
        own_handoff: bool = False,
        supersede: bool = False,
    ) -> Saved:
        """Save the state, and record the reply unless staff took the chat meanwhile.

        The job's fence is checked first, in this same transaction: a job that
        lost its hold writes nothing, and (``supersede``) a newer message waiting
        restarts the turn before anything is saved.

        The takeover and the kill switch are read again here, with the row
        locked, right before the reply is recorded: staff who took the
        conversation while this turn ran win, and the state saved then asks
        nothing the customer will not see. The turn's own handoff is the one
        exemption from the takeover (its acknowledgement goes out), never from
        the kill switch.
        """
        killed = False
        async with self.sessions.begin() as session:
            if loaded.fence is not None:
                await loaded.fence.check(session, supersede)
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
                now = self.clock()
                seq = await insert_reply(session, loaded.conversation_id, reply, now)
                # The outbox row commits with the reply turn: a crash after this
                # transaction can delay the send, never lose it.
                await insert_outbound(session, loaded, seq, reply, ours, now)
        return Saved(expected + 1, sent, killed)

    async def _commit_now(
        self,
        loaded: Loaded,
        memory: Memory,
        request: CommitRequest,
        said: tuple[Segment, ...],
        tools: ToolGateway,
        language: Language,
        u: Understanding,
        outcome: TurnOutcome | None = None,
        supersede: bool = False,
    ) -> RunOutcome:
        """A flow's (or the VIP guard's) write through the commit points.

        ``supersede``: a newer message may still restart the turn up to the
        write itself (the saved intent is then resumed and aborted by the newer
        message, the commit point's own check); never after it.
        """
        try:
            # The mark is this message's own seq: a newer message already stored
            # (this one is a redelivery) makes the write abort.
            intent = build_intent(
                request, loaded.conversation_id, loaded.seq, loaded.seq
            ).model_copy(update={"language": language, "at": self.clock()})
        except ValidationError as exc:
            log.warning("commit_invalid", kind=request.kind, errors=exc.error_count())
            step = Step(memory, (*said, Ask(AskKind.ORDER_CHANGE)))
            return await self._finish(loaded, loaded.version, step, language, outcome)
        # Commit point 1: the intent is durable before the write tool runs.
        pending_state = state_of(
            memory,
            commit=intent,
            handled_seq=loaded.state.handled_seq,
            refused_seq=loaded.state.refused_seq,
            language=language,
        )
        # Never superseded here: a restart after the "yes" must find the intent
        # saved, so the rerun aborts it and shows the confirmation again.
        saved = await self._save(loaded, pending_state, loaded.version)
        version = saved.version
        writes = self._writes(loaded, intent)
        await self._checkpoint(loaded, supersede=supersede)
        result = await execute(writes, loaded.conversation_id, intent)
        if result.status == "done":
            after = without_draft(memory, intent.kind)
            step = Step(after, (*said, *result.segments), None, result)
        elif result.status == "rejected":  # a handoff refused for good
            fallback = await self._without_ticket(loaded, intent, memory)
            step = replace(fallback, segments=(*said, *fallback.segments))
        elif result.status == "aborted":
            aborted = await self._aborted(
                loaded, intent, memory, result, writes, tools, u
            )
            step = replace(aborted, segments=(*said, *aborted.segments))
        elif result.status == "held":  # gated: the retry of this message decides
            told = await self._held(loaded, result, tell=True)
            step = Step(memory, (*said, *told), intent, result, advance=False)
        else:  # the first attempt counts towards MAX_COMMIT_ATTEMPTS
            kept = intent.model_copy(update={"attempts": 1})
            step = Step(memory, said, kept, result, advance=False)
        return await self._finish(loaded, version, step, language, outcome)

    async def _finish(
        self,
        loaded: Loaded,
        version: int,
        step: Step,
        language: Language,
        turn: TurnOutcome | None = None,
        supersede: bool = False,
    ) -> RunOutcome:
        done = await self._close(loaded, version, step, language, turn, supersede)
        if step.keep is not None and not step.advance:
            # A write still to finish: the job runs this message again.
            at = self.clock() + self.held_retry
            return replace(done, retry="write", retry_at=at)
        return done

    async def _close(
        self,
        loaded: Loaded,
        version: int,
        step: Step,
        language: Language,
        turn: TurnOutcome | None = None,
        supersede: bool = False,
    ) -> RunOutcome:
        reply = (
            render(step.segments, step.memory.register, language)
            if step.segments
            else None
        )
        before = loaded.state.handled_seq
        # Never backwards: a confirming message retried after newer ones.
        handled = max(loaded.seq, before) if step.advance else before
        refused = loaded.state.refused_seq
        if step.refused:
            refused = max(loaded.seq, refused)
        final = state_of(
            step.memory,
            commit=step.keep,
            handled_seq=handled,
            refused_seq=refused,
            language=language,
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
        saved = await self._save(
            loaded, final, version, reply, own_handoff, supersede=supersede
        )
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
        said = step.segments if reply is not None else ()
        return RunOutcome(
            kind, loaded.conversation_id, reply, turn, step.commit, said=said
        )

    # --- pre-guards --------------------------------------------------------------

    def _language_of(self, text: str, otherwise: Language) -> Language:
        """The message's language where code can tell, else ``otherwise``."""
        return certain_language(mode_of(text, self.teencode)) or otherwise

    def _window_open(self, loaded: Loaded) -> bool:
        return window_open(loaded.newest_customer_at, self.clock(), self.limits.window)

    async def _record(self, loaded: Loaded, fired: Fired) -> None:
        """The guard's row and its side effects (``guards.record``)."""
        await record_fired(
            self.sessions,
            fired,
            loaded.conversation_id,
            loaded.page_id,
            loaded.first_seq,  # one record per burst and guard, rerun or not
            self._alert_cap(loaded),
            self.clock(),
        )

    async def _quiet(self, loaded: Loaded, fired: Fired) -> RunOutcome:
        """The message is handled with nothing said; a saved intent stays."""
        await self._record(loaded, fired)
        handled = max(loaded.seq, loaded.state.handled_seq)
        done = loaded.state.model_copy(update={"handled_seq": handled})
        await self._save(loaded, done, loaded.version)
        quiet = RunOutcome("guarded", loaded.conversation_id, guard=fired.guard)
        if fired.guard is Guard.KILL_SWITCH and done.commit is not None:
            # The write waits for the switch: the job tries again.
            at = self.clock() + self.held_retry
            return replace(quiet, retry="write", retry_at=at)
        return quiet

    async def _guarded(
        self,
        loaded: Loaded,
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
                neutral(language),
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
        step = Step(memory, (notice,), keep=loaded.state.commit)
        outcome = await self._finish(loaded, loaded.version, step, language)
        return replace(outcome, guard=outcome.guard or fired.guard)

    async def _window_handoff(self, loaded: Loaded) -> None:
        """A ticket for staff, who may still answer (human-agent tag)."""
        conv = loaded.conversation_id
        writes = self._gated(loaded, self.contexts(conv, loaded.hwm, loaded.caller))
        made = await writes.handoff_to_staff(window_ticket(conv, loaded.hwm))
        if isinstance(made, Err):  # no ticket: take the chat and alert anyway
            log.warning("window_handoff_failed", code=made.code.value)
            async with self.sessions.begin() as session:
                if loaded.fence is not None:  # never a takeover by a job that lost it
                    await loaded.fence.check(session, False)
                await failed_handoff_takeover(
                    session, conv, loaded.seq, self.clock(), self._alert_cap(loaded)
                )

    # --- model failures and budgets (exception-matrix rows 13 to 18) ---------------

    async def _react(
        self,
        loaded: Loaded,
        verdict: TurnVerdict,
        outcome: TurnOutcome,
        prefix: tuple[Segment, ...],
        tools: ToolGateway,
        language: Language,
    ) -> RunOutcome | None:
        """The turn's reaction to a failed model call; None: carry on as usual."""
        what = reaction(verdict, outcome)
        if what == "none":
            return None
        log.warning("llm_reaction", reaction=what)
        u = outcome.understanding
        # Nothing was read: drop the clarifying question the fallback reading asks.
        read = u.source != "fallback"
        said = (*prefix, *outcome.segments) if read else prefix
        if what == "cost_cap":
            back = await self._cap_ticket_back(loaded, outcome, said, language)
            if back is not None:
                return back
        if what in ("cost_cap", "model_refused"):
            why = (
                HandoffReason.COST_CAP
                if what == "cost_cap"
                else HandoffReason.MODEL_REFUSED
            )
            request = stopped_request(why, tuple(i.name.value for i in u.intents))
            done = await self._commit_now(
                loaded, outcome.memory, request, said, tools, language, u, outcome
            )
            return replace(done, reaction=what)
        step = Step(outcome.memory, (*prefix, ShopWillReply()))
        if what == "shared_budget" and verdict.refused_scope is not None:
            return await self._shared_budget(
                loaded, verdict.refused_scope, step, language, outcome
            )
        cap = self._alert_cap(loaded)
        alert = AlertKind.LLM_UNAVAILABLE
        await page_alert(self.sessions, alert, loaded, cap, self.clock())
        done = await self._finish(loaded, loaded.version, step, language, outcome)
        return replace(done, reaction=what)

    async def _cap_ticket_back(
        self,
        loaded: Loaded,
        outcome: TurnOutcome,
        said: tuple[Segment, ...],
        language: Language,
    ) -> RunOutcome | None:
        """Over its cap again after a release: back to staff on the open ticket."""
        window = self.budget.conversation_window
        cap = self._alert_cap(loaded)
        ticket = await cap_ticket_back(self.sessions, loaded, window, cap, self.clock())
        if ticket is None:
            return None
        log.info("cap_ticket_reused", ticket_id=ticket)
        ack = StaffWillHelp()
        result = CommitResult("done", (ack,), reason="cap_ticket", handed_off=True)
        step = Step(outcome.memory, (*said, ack), None, result)
        done = await self._finish(loaded, loaded.version, step, language, outcome)
        return replace(done, reaction="cost_cap")

    async def _shared_budget(
        self,
        loaded: Loaded,
        scope: str,
        step: Step,
        language: Language,
        outcome: TurnOutcome | None = None,
    ) -> RunOutcome:
        """A page or the global budget is spent: the template, one alert per window.

        No ticket and no takeover per conversation: this is the flood case. The
        message stays unhandled, so the job replays it when the window turns;
        a replay refused again says nothing: the state saved with the template
        names the message it answered (``refused_seq``), in the same write, so a
        crash between the turn and the job's retry cannot send it twice.
        """
        global_ = scope == GLOBAL_SCOPE
        window = self.budget.global_window if global_ else self.budget.page_window
        now = self.clock()
        cap = self._alert_cap(loaded)
        await budget_alert(self.sessions, scope, loaded, window, cap, now)
        told = loaded.state.refused_seq >= loaded.seq
        segments = () if told else step.segments
        waiting = replace(step, segments=segments, advance=False, refused=True)
        done = await self._finish(loaded, loaded.version, waiting, language, outcome)
        retry_at = window_start(now, window) + window
        return replace(
            done, reaction="shared_budget", retry="shared_budget", retry_at=retry_at
        )
