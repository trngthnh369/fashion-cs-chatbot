"""The ingress worker: one queued row through the engine (Phase 6 slice 1).

``run_once`` claims a row and:

- refuses a page outside the allow-list (checked again after the webhook);
- reconciles an echo of our own reply (its ``metadata`` is the outbound id) and
  never passes an echo to the runner, so the bot can never answer itself;
- runs a customer message through ``TurnRunner.handle``. The reply, if any, is
  already in the outbox (written with the reply turn); the sender sends it.
- defers the row when the outcome asks for a retry: a write still to finish
  (held, unknown, or the kill switch on) at ``retry_at``; a shared-budget
  refusal at the next window, up to ``ingress_replay_max`` replays;
- puts a row back after a state conflict or an error.

No end is silent (the customer was promised an answer or a confirmation):

- a write still held past the ceiling (twice the runner's bound) goes to staff
  through ``TurnRunner.abandon_write`` (a ticket, or a takeover and an alert);
- a refusal out of replays raises ``replay_expired``, and a row that failed
  every claim (a crash loop, or ``ingress_max_attempts`` errors) raises
  ``inbound_failed``: one counting alert per page and alert window each.

Every ``finish`` or ``defer`` the token refused (a lease taken over) is logged
as ``claim_lost``: the only trace of a turn that outlived its lease.

Logs carry the conversation id and codes, never the customer's id or text.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import Settings
from fashioncs.db import outbox
from fashioncs.db.budget import window_start
from fashioncs.db.operations import AlertCap, AlertKind, NewAlert, alert_once
from fashioncs.engine.run_types import Inbound, RunOutcome, StateConflict
from fashioncs.engine.runner import TurnRunner
from fashioncs.ingress import queue
from fashioncs.ingress.queue import Claim
from fashioncs.tools.base import ToolLimits, VerifiedCaller

log = structlog.get_logger(__name__)

Sessions = async_sessionmaker[AsyncSession]
Handled = Literal["done", "deferred", "retry", "expired", "failed", "echo"]
CONFLICT_RETRY = timedelta(seconds=1)
# The worker's backstop over the runner's held-write bound: past it the row is
# failed, the saved intent stays for the conversation's next message.
HELD_CEILING_FACTOR = 2


@dataclass(frozen=True, slots=True)
class WorkerLimits:
    lease: timedelta
    max_attempts: int
    replay_max: int
    error_retry: timedelta
    held_ceiling: timedelta
    alerts: AlertCap  # the window of the per-page queue alerts

    @classmethod
    def from_settings(cls, settings: Settings) -> WorkerLimits:
        return cls(
            lease=timedelta(seconds=settings.ingress_lease_seconds),
            max_attempts=settings.ingress_max_attempts,
            replay_max=settings.ingress_replay_max,
            error_retry=timedelta(seconds=settings.held_retry_seconds),
            held_ceiling=timedelta(
                minutes=settings.held_write_max_minutes * HELD_CEILING_FACTOR
            ),
            alerts=ToolLimits.from_settings(settings).alert_cap(),
        )


@dataclass
class Worker:
    sessions: Sessions
    runner: TurnRunner
    pages: Collection[str]  # the allow-list: the keys of messenger_page_tokens
    limits: WorkerLimits
    clock: Callable[[], datetime]

    async def run_once(self) -> Handled | None:
        """Process one due row; None when the queue has nothing due."""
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
        if c.echo_metadata:
            async with self.sessions.begin() as session:
                await outbox.reconcile_echo(
                    session,
                    c.echo_metadata,
                    c.page_id,
                    c.user_id,
                    c.message_id,
                    self.clock(),
                )
        # A page message that is not ours (staff in the inbox) is left to the
        # takeover detection of a later slice; it never reaches the runner.
        await self._finish(c, "done", "echo")
        return "echo"

    async def _message(self, c: Claim) -> Handled:
        caller = VerifiedCaller("messenger", c.page_id, c.user_id)
        inbound = Inbound(
            caller,
            c.message_id,
            c.text or "",
            image_present=c.image_present,
        )
        overdue = self.clock() - c.received_at >= self.limits.held_ceiling
        try:
            outcome = await self.runner.handle(inbound)
            if outcome.retry == "write" and overdue:
                # The runner could not hand the write to staff in time either.
                log.error("held_write_ceiling", conversation_id=c.conversation_id)
                await self.runner.abandon_write(inbound)
                await self._finish(c, "done", "held_ceiling")
                return "done"
        except StateConflict:
            # Another turn of this chat saved first: run again at once.
            at = self.clock() + CONFLICT_RETRY
            await self._defer(c, at, "conflict", blocking=True)
            return "retry"
        except Exception as exc:
            return await self._error(c, exc)
        return await self._after(c, outcome)

    async def _after(self, c: Claim, outcome: RunOutcome) -> Handled:
        if outcome.retry is None or outcome.retry_at is None:
            await self._finish(c, "done", None)
            return "done"
        refused = outcome.retry == "shared_budget"
        if refused and c.replays >= self.limits.replay_max:
            # The template promised a reply: staff take it from here.
            log.warning("replay_expired", conversation_id=c.conversation_id)
            await self._alert(c, AlertKind.REPLAY_EXPIRED)
            await self._finish(c, "expired", "replays")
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
        await self._alert(c, AlertKind.INBOUND_FAILED)
        await self._finish(c, "failed", reason)
        return "failed"

    async def _alert(self, c: Claim, kind: AlertKind) -> None:
        """One counting alert per page and alert window (never capped)."""
        now, cap = self.clock(), self.limits.alerts
        alert = NewAlert(kind, c.page_id, c.conversation_id, c.page_id, priority="high")
        async with self.sessions.begin() as session:
            await alert_once(session, alert, window_start(now, cap.window), now, cap)

    async def _finish(
        self, c: Claim, status: Literal["done", "expired", "failed"], reason: str | None
    ) -> None:
        if not await queue.finish(self.sessions, c, status, self.clock(), reason):
            log.warning("claim_lost", conversation_id=c.conversation_id, status=status)

    async def _defer(
        self,
        c: Claim,
        at: datetime,
        reason: str,
        blocking: bool = False,
        refused: bool = False,
    ) -> None:
        ok = await queue.defer(self.sessions, c, at, reason, blocking, refused)
        if not ok:
            log.warning("claim_lost", conversation_id=c.conversation_id, status=reason)
