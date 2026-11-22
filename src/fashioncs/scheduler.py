"""The process loop: the queue worker, the reply sender and the sweeps (Phase 6).

Each job is a step that does at most one unit of work and says whether it did
any. ``Scheduler.run`` runs every job as its own task in one process: a busy
job steps again at once, an idle one waits its interval, and a job that raised
waits the error backoff while the others carry on (one failing never silences
another). A job failing ``failure_limit`` times in a row is broken, not unlucky:
it raises ``JobFailing``, the loop stops as on a signal, and ``fashioncs run``
exits non-zero for a supervisor to see. The worker, the sender and the sweeps
are built for several processes at once (leases, ``SKIP LOCKED``), so running
them side by side in one needs nothing new.

Stopping: ``stop`` is an ``asyncio.Event``. A job checks it between steps, so a
turn or a send in flight always finishes (a cancelled send would leave a
``sending`` row that turns ``unknown`` and is never sent again). Waits end
early when it is set. A job ending in a cancel (a ``CancelledError`` leaking
from a library) sets ``stop`` too, so the others finish their step before
``run`` raises it and the caller closes the clients. ``SystemExit`` and
``KeyboardInterrupt`` are not graceful: asyncio raises them out of the event
loop, and ``asyncio.run`` cancels the step in flight (checked on this machine).
``stop_on_signals`` sets it on Ctrl+C, SIGTERM and, on Windows, Ctrl+Break; a
second signal falls back to the default handler, so it ends the process at
once. On Windows, asyncio has no signal handlers and
SIGTERM is never delivered by ``taskkill /F``: use Ctrl+C or Ctrl+Break there.

``Scheduler.drain`` steps every job in turn until a whole round does nothing:
the offline demo and the tests drive the same jobs that way, deterministically.
"""

from __future__ import annotations

import asyncio
import signal
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from types import FrameType

import structlog

from fashioncs.config import Settings

log = structlog.get_logger(__name__)

Step = Callable[[], Awaitable[bool]]  # True: it did some work
STOP_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGBREAK")
    if hasattr(signal, name)
)


class JobFailing(RuntimeError):
    """A job failed ``failure_limit`` steps in a row: the process must stop."""


@dataclass(frozen=True, slots=True)
class LoopIntervals:
    idle: timedelta  # an idle worker or sender looks again after this
    sweep: timedelta  # the sweeps run this often
    backoff: timedelta  # a job that raised tries again after this
    failure_limit: int  # failed steps in a row that stop the process

    @classmethod
    def from_settings(cls, settings: Settings) -> LoopIntervals:
        return cls(
            idle=timedelta(milliseconds=settings.loop_idle_ms),
            sweep=timedelta(seconds=settings.loop_sweep_seconds),
            backoff=timedelta(seconds=settings.loop_error_backoff_seconds),
            failure_limit=settings.loop_failure_limit,
        )


@dataclass(frozen=True, slots=True)
class Job:
    name: str
    step: Step
    idle: timedelta  # the wait after a step that did nothing


async def _wait(stop: asyncio.Event, delay: timedelta) -> None:
    """Sleep ``delay``, or less if ``stop`` is set meanwhile."""
    try:
        await asyncio.wait_for(stop.wait(), delay.total_seconds())
    except TimeoutError:
        return


@dataclass
class Scheduler:
    jobs: Sequence[Job]
    backoff: timedelta
    failure_limit: int

    async def run(self, stop: asyncio.Event) -> None:
        """Run every job until ``stop`` is set; returns once all have stopped.

        Raises what ended a job (``JobFailing``, a cancel), but only after
        every other job has finished the step it was in.
        """
        log.info("loop_started")
        ended = await asyncio.gather(
            *(self._run(job, stop) for job in self.jobs), return_exceptions=True
        )
        log.info("loop_stopped")
        for outcome in ended:
            if isinstance(outcome, BaseException):
                raise outcome

    async def _run(self, job: Job, stop: asyncio.Event) -> None:
        failures = 0
        try:
            while not stop.is_set():
                busy = await self._step(job, failures + 1)
                if busy is None:
                    failures += 1
                    if failures >= self.failure_limit:
                        raise JobFailing(f"{job.name} failed {failures} steps in a row")
                    await _wait(stop, self.backoff)
                    continue
                failures = 0
                if not busy:
                    await _wait(stop, job.idle)
        except BaseException:
            stop.set()  # the others finish their step; run raises this
            raise

    async def _step(self, job: Job, attempt: int) -> bool | None:
        """One step; None when it raised (logged as type and frames only)."""
        try:
            return await job.step()
        except Exception as exc:  # one job failing must not end the others
            log.error(
                "loop_step_failed",
                job=job.name,
                error=type(exc).__name__,
                failures=attempt,
                exc_info=exc,
            )
            return None

    async def drain(self, max_rounds: int = 1000) -> int:
        """Step every job in turn until a round does nothing; the steps taken.

        Raises when a job raises (a demo or a test must not hide a failure)
        or when the work never runs out within ``max_rounds``.
        """
        steps = 0
        for _ in range(max_rounds):
            busy = False
            for job in self.jobs:
                if await job.step():
                    busy = True
                    steps += 1
            if not busy:
                return steps
        raise RuntimeError(f"the loop still had work after {max_rounds} rounds")


def stop_on_signals(stop: asyncio.Event) -> Callable[[], None]:
    """Set ``stop`` on Ctrl+C or SIGTERM; returns a function restoring handlers.

    ``signal.signal``, not ``loop.add_signal_handler``: asyncio on Windows has
    none. The handler runs in the main thread between bytecodes, so it hands
    the event to the loop thread-safely.
    """
    loop = asyncio.get_running_loop()
    previous = {sig: signal.getsignal(sig) for sig in STOP_SIGNALS}

    def stopping(reason: str) -> None:  # in the loop, not in the signal handler
        log.info("loop_stopping", reason=reason)
        stop.set()

    def handler(signum: int, frame: FrameType | None) -> None:
        loop.call_soon_threadsafe(stopping, signal.Signals(signum).name)
        for sig in STOP_SIGNALS:  # a second signal ends the process at once
            signal.signal(sig, signal.SIG_DFL)

    for sig in STOP_SIGNALS:
        signal.signal(sig, handler)

    def restore() -> None:
        for sig, old in previous.items():
            signal.signal(sig, old)

    return restore
