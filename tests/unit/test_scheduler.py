"""The process loop: jobs side by side, a graceful stop, failures kept apart."""

from __future__ import annotations

import asyncio
import signal
from datetime import timedelta

import pytest
from pydantic import ValidationError

from fashioncs.config import Settings
from fashioncs.scheduler import (
    STOP_SIGNALS,
    Job,
    JobFailing,
    LoopIntervals,
    Scheduler,
    stop_on_signals,
)
from fashioncs.serve import missing

TICK = timedelta(milliseconds=5)
LONG = timedelta(seconds=30)
LIMIT = 1000  # failures in a row: high enough that a test never reaches it


class Counter:
    def __init__(self, busy_for: int = 0) -> None:
        self.calls = 0
        self.busy_for = busy_for  # steps that report work before going idle

    async def step(self) -> bool:
        self.calls += 1
        return self.calls <= self.busy_for


class StopsAfter(Counter):
    """An idle job that sets ``stop`` at its ``n``-th step."""

    def __init__(self, stop: asyncio.Event, n: int) -> None:
        super().__init__()
        self.stop, self.n = stop, n

    async def step(self) -> bool:
        await super().step()
        if self.calls >= self.n:
            self.stop.set()
        return False


async def test_a_failing_job_waits_the_backoff_and_never_stops_the_others() -> None:
    tries = Counter()
    stop = asyncio.Event()

    async def broken() -> bool:
        await tries.step()
        raise ConnectionError("database gone")

    worker = StopsAfter(stop, 5)  # steps on while the other one failed
    loop = Scheduler(
        [Job("broken", broken, TICK), Job("worker", worker.step, TICK)], LONG, LIMIT
    )

    await asyncio.wait_for(loop.run(stop), 5)

    assert tries.calls == 1  # the failed one waits the backoff, not its idle


async def test_a_job_failing_step_after_step_stops_the_process() -> None:
    worker = Counter()

    async def broken() -> bool:
        raise ConnectionError("database gone")

    loop = Scheduler(
        [Job("broken", broken, TICK), Job("worker", worker.step, TICK)], TICK, 3
    )

    with pytest.raises(JobFailing, match="broken failed 3 steps in a row"):
        await asyncio.wait_for(loop.run(asyncio.Event()), 1)


async def test_a_success_ends_a_failure_streak() -> None:
    stop = asyncio.Event()
    outcomes = iter([False, False, True, False, False])  # False: it raises

    async def flaky() -> bool:
        ok = next(outcomes, None)
        if ok is None:
            stop.set()
            return False
        if not ok:
            raise ConnectionError("blip")
        return True

    loop = Scheduler([Job("flaky", flaky, TICK)], TICK, 3)

    await asyncio.wait_for(loop.run(stop), 1)  # never 3 failures in a row


class Ended(BaseException):
    """Not an ``Exception``, like a cancel leaking from a library."""


async def test_a_job_ended_by_a_cancel_stops_the_others_after_their_step() -> None:
    started, finished = asyncio.Event(), asyncio.Event()
    sends = Counter()

    async def send() -> bool:  # a reply on its way when the other job dies
        await sends.step()
        started.set()
        await asyncio.sleep(0.05)
        finished.set()
        return True

    async def dying() -> bool:
        await started.wait()
        raise Ended

    loop = Scheduler([Job("sender", send, TICK), Job("dying", dying, TICK)], TICK, 3)

    with pytest.raises(Ended):
        await asyncio.wait_for(loop.run(asyncio.Event()), 1)
    assert finished.is_set()  # the send finished before run raised
    assert sends.calls == 1  # and no new one started


async def test_a_stop_lets_the_step_in_flight_finish() -> None:
    started, finished = asyncio.Event(), asyncio.Event()
    release = asyncio.Event()

    async def send() -> bool:  # a reply on its way: must not be cut off
        started.set()
        await release.wait()
        finished.set()
        return True

    loop = Scheduler([Job("sender", send, TICK)], TICK, LIMIT)
    stop = asyncio.Event()
    task = asyncio.create_task(loop.run(stop))
    await started.wait()
    stop.set()
    await asyncio.sleep(0.02)
    assert not task.done()  # still waiting for the send

    release.set()
    await asyncio.wait_for(task, 1)
    assert finished.is_set()


async def test_an_idle_job_waits_its_interval_and_a_stop_ends_the_wait() -> None:
    sweep = Counter()
    loop = Scheduler([Job("sweep", sweep.step, LONG)], TICK, LIMIT)
    stop = asyncio.Event()
    task = asyncio.create_task(loop.run(stop))
    await asyncio.sleep(0.05)

    stop.set()
    await asyncio.wait_for(task, 1)  # not 30 s: the wait ends with the stop

    assert sweep.calls == 1


async def test_drain_runs_until_a_round_does_nothing() -> None:
    worker, sender = Counter(busy_for=3), Counter(busy_for=1)
    jobs = [Job("w", worker.step, TICK), Job("s", sender.step, TICK)]
    loop = Scheduler(jobs, TICK, LIMIT)

    steps = await loop.drain()

    assert steps == 4
    assert (worker.calls, sender.calls) == (4, 4)


async def test_drain_raises_what_a_job_raises() -> None:
    async def broken() -> bool:
        raise ConnectionError("database gone")

    with pytest.raises(ConnectionError):
        await Scheduler([Job("broken", broken, TICK)], TICK, LIMIT).drain()


async def test_drain_gives_up_on_work_that_never_ends() -> None:
    busy = Counter(busy_for=10**6)

    loop = Scheduler([Job("busy", busy.step, TICK)], TICK, LIMIT)

    with pytest.raises(RuntimeError, match="still had work"):
        await loop.drain(max_rounds=5)


async def test_a_signal_stops_the_loop_and_a_second_one_ends_the_process() -> None:
    stop = asyncio.Event()
    before = {sig: signal.getsignal(sig) for sig in STOP_SIGNALS}
    restore = stop_on_signals(stop)
    try:
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)  # what Ctrl+C delivers
        await asyncio.wait_for(stop.wait(), 1)

        assert all(signal.getsignal(s) == signal.SIG_DFL for s in STOP_SIGNALS)
    finally:
        restore()
    assert {sig: signal.getsignal(sig) for sig in STOP_SIGNALS} == before


def test_every_loop_interval_is_a_bounded_setting() -> None:
    limits = LoopIntervals.from_settings(Settings(_env_file=None))
    assert limits == LoopIntervals(
        idle=timedelta(milliseconds=500),
        sweep=timedelta(seconds=60),
        backoff=timedelta(seconds=5),
        failure_limit=12,
    )
    with pytest.raises(ValidationError, match="loop_idle_ms"):
        Settings(_env_file=None, loop_idle_ms=10)


def test_a_tool_context_is_only_for_the_conversations_own_customer() -> None:
    from typing import Any, cast

    from fashioncs.db.conversations import conversation_id_for
    from fashioncs.runtime import build_contexts
    from fashioncs.tools.base import VerifiedCaller

    none = cast(Any, None)  # never reached: the check comes first
    contexts = build_contexts(
        Settings(_env_file=None), none, none, none, none, none, "build-x"
    )
    owner = VerifiedCaller("messenger", "page-1", "1111")
    theirs = conversation_id_for("messenger", "page-1", "2222")

    with pytest.raises(ValueError, match="not this conversation's customer"):
        contexts(theirs, 0, owner)


def test_a_real_run_refuses_to_start_without_its_settings() -> None:
    from pydantic import SecretStr

    gaps = missing(Settings(_env_file=None))
    assert gaps == [
        "FASHIONCS_MESSENGER_PAGE_TOKENS",
        "FASHIONCS_MESSENGER_APP_SECRET",
        "FASHIONCS_MESSENGER_APP_ID",
        "FASHIONCS_ANTHROPIC_API_KEY",
    ]
    ready = Settings(
        _env_file=None,
        messenger_page_tokens={"page-1": SecretStr("t")},
        messenger_app_secret=SecretStr("s" * 32),
        messenger_app_id="1234",
        anthropic_api_key=SecretStr("k"),
    )
    assert missing(ready) == []
    simulator = Settings(_env_file=None, app_mode="simulator")
    assert any("FASHIONCS_APP_MODE" in gap for gap in missing(simulator))
