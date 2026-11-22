"""The ingress worker: one queued burst through the engine (Phase 6).

``run_once`` claims the oldest due burst of a chat (``ingress.queue``) and:

- refuses a page outside the allow-list (checked again after the webhook);
- reconciles an echo of our own reply (its ``metadata`` is the outbound id) and
  never passes an echo to the runner, so the bot can never answer itself;
- runs the burst through ``TurnRunner.handle`` as one turn: the earlier
  messages ride along as ``parts``. The reply, if any, is already in the outbox
  (written with the reply turn); the sender sends it.
- defers the burst when the outcome asks for a retry: a write still to finish
  (held, unknown, or the kill switch on) at ``retry_at``; a shared-budget
  refusal at the next window, up to ``ingress_replay_max`` replays;
- puts a burst back after a state conflict or an error.

The hold on the chat (slice 2):

- **Lease renewal.** While the turn runs, the lease is pushed forward every
  third of it. A renewal that fails means the hold is gone: the turn is
  cancelled and nothing more is written (no finish, no defer).
- **The fence.** The runner checks the claim token inside every state save
  (``QueueFence``), and before a write tool runs: a job that lost its hold
  writes nothing (``LostLock``).
- **Supersede.** A newer message of the chat, arriving before the turn had any
  effect, restarts it with every message (``Superseded``): at most
  ``turn_recompute_max`` times and within ``turn_deadline_seconds`` of the
  claim. After that the turn finishes, and newer messages are the next turn.

No end is silent (the customer was promised an answer or a confirmation):

- a write still held past the ceiling (twice the runner's bound) goes to staff
  through ``TurnRunner.abandon_write`` (a ticket, or a takeover and an alert);
- a refusal out of replays raises ``replay_expired``, and a burst that failed
  every claim (a crash loop, or ``ingress_max_attempts`` errors) raises
  ``inbound_failed``: one counting alert per page and alert window each.

Platform facts (``docs/library-notes.md``, "Meta Messenger Platform"):

- deliveries that failed are retried and can arrive out of order, so a burst's
  messages reach the runner in the order of their platform timestamps;
- an echo reconciles one of our replies only when it names our app
  (``messenger_app_id``): the Page Inbox and other apps send echoes too; an
  echo of a message not in our outbox from another app is a staff reply, which
  takes the chat (exception-matrix row 20, ``takeover.staff_echo``);
- ``typing_on`` is sent when a burst's turn starts, behind the send checks,
  next to the turn and never in its way (``channels.sender.Typing``).

Every ``finish`` or ``defer`` the token refused is logged as ``claim_lost``.
Logs carry the conversation id and codes, never the customer's id or text.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, TypeVar

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.channels.sender import Typing
from fashioncs.config import Settings
from fashioncs.db import outbox
from fashioncs.db.budget import window_start
from fashioncs.db.operations import AlertCap, AlertKind, NewAlert, alert_once
from fashioncs.engine.run_types import (
    Inbound,
    InboundPart,
    LostLock,
    RunOutcome,
    StateConflict,
    Superseded,
)
from fashioncs.engine.runner import TurnRunner
from fashioncs.engine.takeover import staff_echo
from fashioncs.ingress import queue
from fashioncs.ingress.queue import Claim, Part
from fashioncs.tools.base import ToolLimits, VerifiedCaller

log = structlog.get_logger(__name__)

T = TypeVar("T")
Sessions = async_sessionmaker[AsyncSession]
Handled = Literal["done", "deferred", "retry", "expired", "failed", "echo", "lost"]
CONFLICT_RETRY = timedelta(seconds=1)
# The worker's backstop over the runner's held-write bound.
HELD_CEILING_FACTOR = 2
# The lease is renewed this often while a turn runs (a third of the lease).
RENEWALS_PER_LEASE = 3
# Who took a chat by a page echo that names no app (the outbox alone decided).
STAFF_ECHO = "page-echo"


@dataclass(frozen=True, slots=True)
class WorkerLimits:
    lease: timedelta
    max_attempts: int
    replay_max: int
    error_retry: timedelta
    held_ceiling: timedelta
    alerts: AlertCap  # the window of the per-page queue alerts
    deadline: timedelta  # supersede only within this long of the claim
    recompute_max: int
    renew_every: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> WorkerLimits:
        lease = timedelta(seconds=settings.ingress_lease_seconds)
        return cls(
            lease=lease,
            max_attempts=settings.ingress_max_attempts,
            replay_max=settings.ingress_replay_max,
            error_retry=timedelta(seconds=settings.held_retry_seconds),
            held_ceiling=timedelta(
                minutes=settings.held_write_max_minutes * HELD_CEILING_FACTOR
            ),
            alerts=ToolLimits.from_settings(settings).alert_cap(),
            deadline=timedelta(seconds=settings.turn_deadline_seconds),
            recompute_max=settings.turn_recompute_max,
            renew_every=lease / RENEWALS_PER_LEASE,
        )


@dataclass(frozen=True, slots=True)
class QueueFence:
    """The runner's view of this job's hold (``TurnFence``).

    ``until``: a newer message supersedes the turn only before this time (the
    turn deadline); None once the recomputes are spent.
    """

    claim: Claim
    until: datetime | None
    clock: Callable[[], datetime]

    async def check(self, session: AsyncSession, supersede: bool) -> None:
        if not await queue.holds(session, self.claim):
            raise LostLock(self.claim.conversation_id)
        open_ = supersede and self.until is not None and self.clock() < self.until
        if open_ and await queue.newer_waiting(session, self.claim):
            raise Superseded(self.claim.conversation_id)


def _in_order(c: Claim) -> list[Part]:
    """The burst's messages in platform order (arrival order when one has none)."""
    newest = Part(c.queue_id, c.message_id, c.text, c.image_present, c.platform_at)
    messages = [*c.parts, newest]
    if any(m.platform_at is None for m in messages):
        return messages
    return sorted(messages, key=lambda m: (m.platform_at, m.queue_id))


@dataclass
class Worker:
    sessions: Sessions
    runner: TurnRunner
    pages: Collection[str]  # the allow-list: the keys of messenger_page_tokens
    limits: WorkerLimits
    clock: Callable[[], datetime]
    typing: Typing | None = None
    app_id: str | None = None  # our Meta app: only its echoes reconcile a reply
    staff_app_ids: Collection[str] = ()  # apps whose echoes are staff replies

    async def run_once(self) -> Handled | None:
        """Process one due burst; None when the queue has nothing due."""
        c = await queue.claim(self.sessions, self.clock(), self.limits.lease)
        if c is None:
            return None
        if c.page_id not in self.pages:
            log.warning("inbound_page_not_allowed", conversation_id=c.conversation_id)
            await self._finish(c, "failed", "page")
            return "failed"
        if c.attempts > self.limits.max_attempts:
            # Claimed again and again without an outcome: it kills its worker.
            return await self._give_up(c, "attempts")
        if c.kind == "echo":
            return await self._echo(c)
        return await self._message(c)

    async def _echo(self, c: Claim) -> Handled:
        """A page message: ours reconciles its reply, a staff one takes the chat.

        A self-takeover would silence the bot until someone releases the chat,
        so taking needs positive evidence on both counts: the message is not in
        our outbox and it names a staff app (``staff_app_ids``, the Page
        Inbox). Another app's message (an away message, a broadcast tool) takes
        nothing. One naming no app cannot be told from a staff reply: nothing
        is taken and staff are told (a counting alert). Without ``app_id``
        configured (never in prod) the outbox alone decides.

        Our outbox is matched by the platform's message id; by ``metadata``
        too only without ``app_id``, since any app can set ``metadata`` and
        our own echo is told by its app id.
        """
        our_app = self.app_id is not None and c.echo_app_id == self.app_id
        async with self.sessions.begin() as session:
            if c.echo_metadata and (self.app_id is None or our_app):
                await outbox.reconcile_echo(
                    session,
                    c.echo_metadata,
                    c.page_id,
                    c.user_id,
                    c.message_id,
                    self.clock(),
                )
            claimed = c.echo_metadata if self.app_id is None else None
            known = await outbox.in_outbox(
                session, claimed, c.message_id, c.page_id, c.user_id
            )
        if not (our_app or known):
            await self._other_echo(c)
        await self._finish(c, "done", "echo")
        return "echo"

    async def _other_echo(self, c: Claim) -> None:
        if self.app_id is None or c.echo_app_id in self.staff_app_ids:
            await self._staff_echo(c)
        elif c.echo_app_id is None:
            log.warning("echo_unattributed", conversation_id=c.conversation_id)
            await self._alert(c, AlertKind.ECHO_UNATTRIBUTED, open_only=True)
        else:
            log.info("echo_other_app", conversation_id=c.conversation_id)

    async def _staff_echo(self, c: Claim) -> None:
        by = f"app-{c.echo_app_id}" if c.echo_app_id else STAFF_ECHO
        await staff_echo(
            self.sessions,
            c.conversation_id,
            ("messenger", c.page_id, c.user_id),
            c.message_id,
            by,
            c.platform_at,  # None: its age is unknown (see ``staff_echo``)
            self.clock(),
        )

    def _inbound(self, c: Claim, until: datetime | None) -> Inbound:
        caller = VerifiedCaller("messenger", c.page_id, c.user_id)
        *earlier, last = _in_order(c)
        return Inbound(
            caller,
            last.message_id,
            last.text or "",
            image_present=c.image_present or any(p.image_present for p in c.parts),
            parts=tuple(InboundPart(p.message_id, p.text or "") for p in earlier),
            fence=QueueFence(c, until, self.clock),
        )

    async def _typing(self, c: Claim) -> None:
        if self.typing is not None:
            await self.typing.start(
                c.page_id, c.conversation_id, c.user_id, c.received_at
            )

    async def _message(self, c: Claim) -> Handled:
        bubble = asyncio.ensure_future(self._typing(c))
        try:
            return await self._attempts(c)
        finally:
            # Done with the turn either way; its outcome never waits on it.
            if not bubble.done():
                bubble.cancel()
            await asyncio.gather(bubble, return_exceptions=True)

    async def _attempts(self, c: Claim) -> Handled:
        deadline, recomputes = self.clock() + self.limits.deadline, 0
        while True:
            until = deadline if recomputes < self.limits.recompute_max else None
            inbound = self._inbound(c, until)
            try:
                return await self._turn(c, inbound)
            except Superseded:
                wider = await queue.extend(
                    self.sessions, c, self.clock(), self.limits.lease
                )
                recomputes += 1
                if wider is None:
                    # Nothing could join (the burst is full, or the hold is
                    # going): rerun as it is, with no further restart.
                    log.warning(
                        "supersede_without_rows", conversation_id=c.conversation_id
                    )
                    recomputes = self.limits.recompute_max
                else:
                    c = wider
                log.info(
                    "turn_superseded",
                    conversation_id=c.conversation_id,
                    attempts=recomputes,
                    checked=len(c.batch),
                )
            except LostLock:
                log.warning("lease_lost", conversation_id=c.conversation_id)
                return "lost"

    async def _turn(self, c: Claim, inbound: Inbound) -> Handled:
        overdue = self.clock() - c.received_at >= self.limits.held_ceiling
        try:
            outcome = await self._leased(c, self.runner.handle(inbound))
            if outcome.retry == "write" and overdue:
                # The runner could not hand the write to staff in time either.
                log.error("held_write_ceiling", conversation_id=c.conversation_id)
                await self._leased(c, self.runner.abandon_write(inbound))
                await self._finish(c, "done", "held_ceiling")
                return "done"
        except (Superseded, LostLock):
            raise  # the hold's own signals: never counted as an error
        except StateConflict:
            # Another turn of this chat saved first: run again at once.
            at = self.clock() + CONFLICT_RETRY
            await self._defer(c, at, "conflict", blocking=True)
            return "retry"
        except Exception as exc:
            return await self._error(c, exc)
        return await self._after(c, outcome)

    async def _leased(self, c: Claim, work: Awaitable[T]) -> T:
        """Run ``work`` while renewing the lease; a lost hold cancels it.

        The turn task never outlives this call: whatever ends it (the result,
        a lost hold, a failed renewal, the worker itself being cancelled), an
        unfinished task is cancelled and awaited before control leaves.
        """
        task = asyncio.ensure_future(work)
        every = self.limits.renew_every.total_seconds()
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=every)
                if task in done:
                    return task.result()
                until = self.clock() + self.limits.lease
                try:
                    held = await queue.renew(self.sessions, c, until)
                except Exception as exc:  # a renewal that cannot run: not ours
                    log.warning("lease_renew_failed", error=type(exc).__name__)
                    held = False
                if not held:
                    raise LostLock(c.conversation_id)
        finally:
            if not task.done():
                task.cancel()
                # Wait it out; its own error or cancellation is not ours.
                await asyncio.gather(task, return_exceptions=True)

    async def _after(self, c: Claim, outcome: RunOutcome) -> Handled:
        if outcome.retry is None or outcome.retry_at is None:
            await self._finish(c, "done", None)
            return "done"
        refused = outcome.retry == "shared_budget"
        if refused and c.replays >= self.limits.replay_max:
            # The template promised a reply: staff take it from here.
            log.warning("replay_expired", conversation_id=c.conversation_id)
            if await self._finish(c, "expired", "replays"):
                await self._alert(c, AlertKind.REPLAY_EXPIRED)
            return "expired"
        await self._defer(c, outcome.retry_at, outcome.retry, refused=refused)
        return "deferred"

    async def _error(self, c: Claim, exc: Exception) -> Handled:
        log.error(
            "inbound_failed",
            conversation_id=c.conversation_id,
            error=type(exc).__name__,
            attempts=c.attempts,
        )
        if c.attempts >= self.limits.max_attempts:
            return await self._give_up(c, "errors")
        at = self.clock() + self.limits.error_retry
        await self._defer(c, at, "error", blocking=True)
        return "retry"

    async def _give_up(self, c: Claim, reason: str) -> Handled:
        log.error("inbound_given_up", conversation_id=c.conversation_id, reason=reason)
        # Closed first, under the token: a job that lost the chat raises nothing.
        if await self._finish(c, "failed", reason):
            await self._alert(c, AlertKind.INBOUND_FAILED)
        return "failed"

    async def _alert(self, c: Claim, kind: AlertKind, open_only: bool = False) -> None:
        """One counting alert per page and alert window (never capped)."""
        now, cap = self.clock(), self.limits.alerts
        alert = NewAlert(kind, c.page_id, c.conversation_id, c.page_id, priority="high")
        since = window_start(now, cap.window)
        async with self.sessions.begin() as session:
            await alert_once(session, alert, since, now, cap, open_only=open_only)

    async def _finish(
        self, c: Claim, status: Literal["done", "expired", "failed"], reason: str | None
    ) -> bool:
        if await queue.finish(self.sessions, c, status, self.clock(), reason):
            return True
        log.warning("claim_lost", conversation_id=c.conversation_id, status=status)
        return False

    async def _defer(
        self,
        c: Claim,
        at: datetime,
        reason: str,
        blocking: bool = False,
        refused: bool = False,
    ) -> None:
        ok = await queue.defer(
            self.sessions, c, at, reason, blocking, refused, now=self.clock()
        )
        if not ok:
            log.warning("claim_lost", conversation_id=c.conversation_id, status=reason)
