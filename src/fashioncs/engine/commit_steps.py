"""The commit steps of a turn: resume a saved write, its aborts and its bound.

A mixin of ``TurnRunner`` (split out of ``runner.py`` to keep it readable): it
uses the runner's sessions, clock, tool contexts, write gateway and breaker,
and the held-write bound. Every write passes the write gate (kill switch and
breaker); the handoff never does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.operations import AlertCap, AlertKind, failed_handoff_takeover
from fashioncs.engine.commit import CommitResult, escalate, execute
from fashioncs.engine.drafts import MAX_ABORTS, CommitKind
from fashioncs.engine.gateway import ToolGateway, TurnCache, WriteGateway
from fashioncs.engine.memory import Memory, Pending
from fashioncs.engine.reactions import page_alert
from fashioncs.engine.render import Ask, Segment
from fashioncs.engine.run_types import (
    FLOW_OF_KIND,
    MAX_COMMIT_ATTEMPTS,
    Contexts,
    Loaded,
    Step,
    aborts_of,
    after_abort,
    neutral,
    without_draft,
)
from fashioncs.engine.state import CommitIntent, state_of
from fashioncs.engine.understanding import Entities, Understanding
from fashioncs.engine.write_claims import (
    ComplaintHandedOff,
    StaffWillHelp,
    WriteReceived,
)
from fashioncs.engine.write_flows import STATEFUL
from fashioncs.engine.write_gate import Breaker, GatedWrites
from fashioncs.tools.base import ToolContext
from fashioncs.tools.handoff import HandoffInput, HandoffReason

log = structlog.get_logger(__name__)


class CommitSteps:
    """The write side of ``TurnRunner``; its attributes are the runner's fields."""

    sessions: async_sessionmaker[AsyncSession]
    contexts: Contexts
    clock: Callable[[], datetime]
    writes: Callable[[ToolContext], WriteGateway]
    breaker: Breaker | Literal["llm"] | None
    held_bound: timedelta

    async def _checkpoint(self, loaded: Loaded, supersede: bool) -> None:
        """The fence between steps: the hold is still ours, and (``supersede``) no
        newer message waits. Writes in their own transactions get this check."""
        if loaded.fence is None:
            return
        async with self.sessions() as session:
            await loaded.fence.check(session, supersede)

    def _writes(self, loaded: Loaded, intent: CommitIntent) -> WriteGateway:
        # Always the confirming turn's mark: a newer message must abort the write.
        ctx = self.contexts(loaded.conversation_id, intent.inbound_hwm, loaded.caller)
        return self._gated(loaded, ctx)

    def _gated(self, loaded: Loaded, ctx: ToolContext) -> WriteGateway:
        """Every write passes the kill switch and the breaker (``write_gate``)."""
        breaker = self.breaker if isinstance(self.breaker, Breaker) else None
        return GatedWrites(
            self.writes(ctx), self.sessions, loaded.page_id, breaker, loaded.fence
        )

    async def _resume(
        self,
        loaded: Loaded,
        intent: CommitIntent,
        memory: Memory,
        tools: ToolGateway | None,
    ) -> Step:
        """A saved intent first; ``tools`` given: show the draft again on an abort."""
        log.info("commit_resume", kind=intent.kind, attempts=intent.attempts)
        writes = self._writes(loaded, intent)
        await self._checkpoint(loaded, supersede=False)  # still ours, before the write
        result = await execute(writes, loaded.conversation_id, intent)
        if result.status == "done":
            return Step(
                without_draft(memory, intent.kind), result.segments, None, result
            )
        if result.status == "aborted":
            return await self._aborted(
                loaded, intent, memory, result, writes, tools, neutral(intent.language)
            )
        if result.status == "rejected":  # a handoff refused for good
            return await self._without_ticket(loaded, intent, memory)
        if result.status == "held":  # gated: no attempt counted, the retry decides
            if self._overdue(intent):  # held too long: staff take the request
                gave_up = await escalate(
                    writes, loaded.conversation_id, intent, "held_too_long"
                )
                if gave_up.status == "done":
                    after = without_draft(memory, intent.kind)
                    return Step(after, gave_up.segments, None, gave_up)
            # The job's retry says nothing more: the customer was told at the hold.
            told = await self._held(loaded, result, tell=tools is None)
            # An intent saved before the bound existed starts its clock now.
            kept = (
                intent if intent.at else intent.model_copy(update={"at": self.clock()})
            )
            return Step(memory, told, kept, result, advance=False)
        attempts = intent.attempts + 1
        if attempts < MAX_COMMIT_ATTEMPTS:
            kept = intent.model_copy(update={"attempts": attempts})
            return Step(memory, (), kept, result, advance=False)
        if intent.kind == "handoff":  # still failing: staff take it without one
            return await self._without_ticket(loaded, intent, memory)
        gave_up = await escalate(writes, loaded.conversation_id, intent, "attempts")
        if gave_up.status != "done":  # not even staff reached: keep it, retry later
            kept = intent.model_copy(update={"attempts": attempts})
            return Step(memory, (), kept, gave_up, advance=False)
        return Step(without_draft(memory, intent.kind), gave_up.segments, None, gave_up)

    async def _without_ticket(
        self, loaded: Loaded, intent: CommitIntent, memory: Memory
    ) -> Step:
        """The handoff could not be written: take the chat and alert staff (once)."""
        async with self.sessions.begin() as session:
            if loaded.fence is not None:  # never a takeover by a job that lost it
                await loaded.fence.check(session, False)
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
        return Step(without_draft(memory, intent.kind), (ack,), None, result)

    async def _aborted(
        self,
        loaded: Loaded,
        intent: CommitIntent,
        memory: Memory,
        result: CommitResult,
        writes: WriteGateway,
        tools: ToolGateway | None,
        u: Understanding,
    ) -> Step:
        bumped = after_abort(memory, intent)
        if aborts_of(bumped, intent.kind) > MAX_ABORTS:
            gave_up = await escalate(writes, loaded.conversation_id, intent, "aborts")
            if gave_up.status != "done":  # the retry aborts and escalates again
                return Step(memory, (), intent, gave_up, advance=False)
            return Step(
                without_draft(memory, intent.kind), gave_up.segments, None, gave_up
            )
        if tools is None:  # a newer message follows: it decides what comes next
            return Step(bumped, (), None, result)
        shown, requoted = await self._requote(u, bumped, intent.kind, tools)
        return Step(requoted, shown, None, result)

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

    def _alert_cap(self, loaded: Loaded) -> AlertCap:
        """The same budgets the turn's tools use (one source per turn)."""
        ctx = self.contexts(loaded.conversation_id, loaded.hwm, loaded.caller)
        return ctx.limits.alert_cap()

    def _overdue(self, intent: CommitIntent) -> bool:
        """A draft or return saved longer ago than the held-write bound."""
        if intent.kind == "handoff" or intent.at is None:
            return False  # a handoff is never held; an old intent is stamped first
        return self.clock() - intent.at >= self.held_bound

    async def _hand_over(self, loaded: Loaded, intent: CommitIntent) -> Loaded:
        """The kill switch outlasted the bound: staff take the write, silently."""
        writes = self._writes(loaded, intent)
        gave_up = await escalate(writes, loaded.conversation_id, intent, "held")
        if gave_up.status != "done":
            return loaded  # not even staff reached: it waits for the next try
        state = loaded.state
        memory = without_draft(state.memory(), intent.kind)
        cleared = state_of(
            memory,
            handled_seq=state.handled_seq,
            refused_seq=state.refused_seq,
            language=state.language,
        )
        return replace(loaded, state=cleared)

    async def _held(
        self, loaded: Loaded, result: CommitResult, tell: bool
    ) -> tuple[Segment, ...]:
        """A held write. The kill switch: silent. The breaker: one counting alert,
        and (``tell``) the customer hears it was received, never that it is done.
        """
        if result.reason != "breaker":
            return ()
        cap = self._alert_cap(loaded)
        alert = AlertKind.WRITE_HELD
        await page_alert(self.sessions, alert, loaded, cap, self.clock())
        return (WriteReceived(),) if tell else ()
