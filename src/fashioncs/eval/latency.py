"""The HTTP-path latency runner and the frozen latency protocol (Phase 7.5).

``eval/latency_protocol.yaml`` is frozen before the first measurement and
committed (``tests/unit/test_latency.py`` pins its digest): the weights of the
blended number, the burst schedules and their gaps, the concurrency levels, the
cache states, the declared send-latency profile (injected and reported as
simulated), the targets, and the expected outcome stated before measuring.

The runner drives the real path, as the demo does but on a real clock: a signed
webhook to the real handler (in process, no server), the queue, the debounce,
the worker and the sender, with ``FakeGraph`` behind a delay drawn from the
declared send profile. A span runs from the last customer message of a burst
(the moment it is posted) to the burst's last send returning, once the PSID
has nothing left in the queue or the outbox (``time.perf_counter``). The
clock the engine reads is the simulated start plus real elapsed time, so order
ages and policy revisions keep the simulated date while debounces and
timeouts run in real time.

Latency runs need the owner's key (``fashioncs eval latency --yes``); the
implementer builds and tests the runner on ``FakeLLM`` only.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from sqlalchemy import func, select

from fashioncs.api.app import create_app
from fashioncs.channels.graph import FakeGraph
from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset
from fashioncs.db.models import InboundMessage, OutboundMessage
from fashioncs.engine.run_types import RunOutcome
from fashioncs.engine.runner import Inbound, TurnRunner
from fashioncs.eval.actions import turn_type
from fashioncs.eval.families import SimScenario
from fashioncs.eval.gate import GATED_LATENCY
from fashioncs.eval.scenario_run import EVAL_START
from fashioncs.eval.simulator import SimulatedCustomer, SimulatorError, customer_line
from fashioncs.eval.styles import seeded
from fashioncs.knowledge.normalize import Teencode
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.llm.port import LLMClient
from fashioncs.runtime import (
    build_contexts,
    build_jobs,
    build_runner,
    build_scheduler,
    build_sender,
    build_worker,
)
from fashioncs.tools.fakes import FakePolicyLookup, FakeProductSearch

WEBHOOK = "/webhooks/messenger"
REPLY_TIMEOUT_S = 90.0
POLL_S = 0.05
# Rows still on their way: a message not yet answered, a reply not yet sent.
BUSY_INBOUND = ("pending", "processing", "deferred")
BUSY_OUTBOUND = ("pending", "sending")
Z95 = NormalDist().inv_cdf(0.95)


class SendProfile(BaseModel):
    """The declared send latency (lognormal through its p50 and p95)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    p50_ms: int = Field(gt=0)
    p95_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> SendProfile:
        if self.p95_ms < self.p50_ms:
            raise ValueError("p95 below p50")
        return self

    def sample_s(self, u: float) -> float:
        """The delay at quantile ``u`` in (0, 1)."""
        mu = math.log(self.p50_ms)
        sigma = (math.log(self.p95_ms) - mu) / Z95
        return math.exp(mu + sigma * NormalDist().inv_cdf(u)) / 1000


class Targets(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    p50_s: float = Field(gt=0)
    p95_s: float = Field(gt=0)


class LatencyProtocol(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    frozen: date
    rule: str = Field(min_length=1)  # how the weights were derived, in one line
    source: str  # what they were derived from
    weights: dict[str, float]  # by journey, summing to 1
    bursts: dict[str, tuple[int, ...]]  # name -> gaps (ms) between messages
    concurrency: tuple[int, ...] = Field(min_length=1)
    cache_states: tuple[Literal["cold", "warm"], ...] = Field(min_length=1)
    send_profile: SendProfile
    debounce_trial_ms: tuple[int, int]  # the plan's 800 ms vs 300 ms trial
    targets: Targets
    expected: str = Field(min_length=1)  # stated before measuring

    @model_validator(mode="after")
    def _weights(self) -> LatencyProtocol:
        if abs(sum(self.weights.values()) - 1.0) > 1e-3:
            raise ValueError("weights do not sum to 1")
        if "single" not in self.bursts or self.bursts["single"] != ():
            raise ValueError("a 'single' burst with no gaps is required")
        return self


def load_protocol(path: Path) -> LatencyProtocol:
    return LatencyProtocol.model_validate(yaml.safe_load(path.read_text("utf-8")))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def journey_weights(scenarios: Sequence[SimScenario]) -> dict[str, float]:
    """The protocol's rule: each journey's share of the coverage-set variants."""
    by = Counter(s.journey for s in scenarios)
    total = sum(by.values())
    return {j: round(n / total, 4) for j, n in sorted(by.items())}


# --- measuring ------------------------------------------------------------------------


@dataclass
class HybridClock:
    """Simulated start plus real elapsed time (monotonic)."""

    start: datetime = EVAL_START
    t0: float = field(default_factory=time.monotonic)

    def __call__(self) -> datetime:
        return self.start + timedelta(seconds=time.monotonic() - self.t0)

    def now(self) -> datetime:
        return self()


@dataclass
class TimedGraph:
    """``FakeGraph`` behind the declared send delay; when each send returned,
    and its text, by recipient."""

    profile: SendProfile
    inner: FakeGraph = field(default_factory=FakeGraph)
    returned: dict[str, list[tuple[float, str]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    _n: int = 0

    async def send_action(
        self, page_id: str, token: SecretStr, recipient_id: str, action: str
    ) -> None:
        await self.inner.send_action(page_id, token, recipient_id, action)

    async def send_text(
        self,
        page_id: str,
        token: SecretStr,
        recipient_id: str,
        text: str,
        metadata: str,
    ) -> str:
        self._n += 1
        u = seeded("send", str(self._n)).random()
        await asyncio.sleep(self.profile.sample_s(min(max(u, 1e-6), 1 - 1e-6)))
        message_id = await self.inner.send_text(
            page_id, token, recipient_id, text, metadata
        )
        self.returned[recipient_id].append((time.perf_counter(), text))
        return message_id


@dataclass
class TypedRunner:
    """The turn runner, keeping each turn's type by recipient (the worker
    calls it; the HTTP path gives the outcome to no one else)."""

    inner: TurnRunner
    types: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    async def handle(self, inbound: Inbound, *args: Any, **kwargs: Any) -> RunOutcome:
        outcome = await self.inner.handle(inbound, *args, **kwargs)
        if outcome.reply is not None:
            self.types[inbound.caller.channel_user_id].append(turn_type(outcome))
        return outcome

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass(frozen=True, slots=True)
class Span:
    journey: str
    turn_type: str
    burst: str
    cache: str
    seconds: float  # the last post of the burst to its last send
    replies: int  # sends for this burst (one, when the debounce merged it)


@dataclass
class LatencyRun:
    """What one latency run measured, and what it could not time."""

    burst: str
    concurrency: int
    spans: list[Span] = field(default_factory=list)
    conversations: int = 0
    aborted: int = 0  # the simulated customer could not play its turn
    silent_turns: int = 0  # no send answered the last message: nothing to time


def _parts(text: str, pieces: int) -> list[str]:
    words = text.split()
    if pieces <= 1 or len(words) < pieces:
        return [text]
    size = math.ceil(len(words) / pieces)
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


@dataclass
class HttpPath:
    """One process's HTTP path: app, loop, graph and clock."""

    settings: Settings
    sessions: Any
    graph: TimedGraph
    runner: TypedRunner
    clock: HybridClock
    _mid: int = 0

    @property
    def page(self) -> str:
        (page,) = self.settings.messenger_page_tokens
        return page

    async def post(self, psid: str, text: str) -> None:
        self._mid += 1
        event = {
            "sender": {"id": psid},
            "recipient": {"id": self.page},
            "timestamp": int(self.clock().timestamp() * 1000),
            "message": {"mid": f"m_lat_{psid}_{self._mid}", "text": text},
        }
        body = json.dumps(
            {"object": "page", "entry": [{"id": self.page, "messaging": [event]}]}
        ).encode()
        secret = self.settings.messenger_app_secret
        if secret is None:
            raise ValueError("latency settings need an app secret")
        signature = hmac.new(secret.get_secret_value().encode(), body, hashlib.sha256)
        app = create_app(self.settings, self.sessions, self.clock, configure=False)
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://lat") as c:
            answer = await c.post(
                WEBHOOK,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Hub-Signature-256": f"sha256={signature.hexdigest()}",
                },
            )
        if answer.status_code != httpx2.codes.OK:
            raise RuntimeError(f"the webhook answered {answer.status_code}")

    async def burst(
        self, psid: str, parts: Sequence[str], gaps_ms: Sequence[int]
    ) -> float:
        """Post the parts with their gaps; the moment the last one was posted."""
        for i, part in enumerate(parts):
            if i:
                await asyncio.sleep(gaps_ms[min(i - 1, len(gaps_ms) - 1)] / 1000)
            last = time.perf_counter()
            await self.post(psid, part)
        return last

    async def quiet(self, psid: str) -> bool:
        """Nothing of this PSID's is left in the queue or the outbox."""
        async with self.sessions() as session:
            inbound = await session.scalar(
                select(func.count())
                .select_from(InboundMessage)
                .where(
                    InboundMessage.user_id == psid,
                    InboundMessage.status.in_(BUSY_INBOUND),
                )
            )
            outbound = await session.scalar(
                select(func.count())
                .select_from(OutboundMessage)
                .where(
                    OutboundMessage.user_id == psid,
                    OutboundMessage.status.in_(BUSY_OUTBOUND),
                )
            )
        return not inbound and not outbound

    async def settle(self, psid: str, seen: int) -> list[tuple[float, str]]:
        """Wait until the PSID is quiet; the sends since ``seen`` (none: the
        bot went silent). A send is marked sent only after it returned, so a
        quiet PSID has every send of the burst on record."""
        deadline = time.monotonic() + REPLY_TIMEOUT_S
        while not await self.quiet(psid):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{psid} not quiet in {REPLY_TIMEOUT_S} s")
            await asyncio.sleep(POLL_S)
        return self.graph.returned[psid][seen:]


async def measure(
    settings: Settings,
    sessions: Any,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    teencode: Teencode,
    bot: LLMClient,
    customer: Callable[[SimScenario], LLMClient],
    scenarios: Sequence[SimScenario],
    protocol: LatencyProtocol,
    burst: str = "single",
    concurrency: int = 1,
    clear: Callable[[], Awaitable[None]] | None = None,
) -> LatencyRun:
    """Every scenario once over the HTTP path, in batches of ``concurrency``
    (``batches``), bot data cleared before each batch (``clear``: per-page
    lookup limits and the budget window are shared, as in Tier 2). The
    customer is the Tier 2 one (``simulator.customer_line``: authored lines,
    then the model, then the writing style); the opening is sent as ``burst``,
    later turns one message each. A turn's span ends at its last send once
    the PSID is quiet, so a burst past the debounce cap (one reply per part)
    is timed to its last reply."""
    clock = HybridClock()
    contexts = build_contexts(
        settings,
        sessions,
        knowledge,
        FakeProductSearch.from_dataset(dataset),
        FakePolicyLookup(),
        clock,
        "build-latency",
    )
    graph = TimedGraph(protocol.send_profile)
    runner = TypedRunner(
        build_runner(settings, sessions, bot, contexts, teencode, clock)
    )
    worker = build_worker(settings, sessions, runner, clock, graph)  # type: ignore[arg-type]
    sender = build_sender(settings, sessions, graph, clock)
    scheduler = build_scheduler(
        settings, build_jobs(settings, sessions, worker, sender, clock)
    )
    path = HttpPath(settings, sessions, graph, runner, clock)
    owners = {str(c["messenger_psid"]) for c in dataset.tables["customers"]}
    run = LatencyRun(burst=burst, concurrency=concurrency)
    warm_at: float | None = None
    stop = asyncio.Event()
    loop = asyncio.create_task(scheduler.run(stop))

    async def one(psid: str, scenario: SimScenario) -> None:
        nonlocal warm_at
        sim = SimulatedCustomer(scenario, customer(scenario))
        history: list[tuple[str, str]] = []
        for turn in range(1, scenario.max_turns + 1):
            try:
                text, _events, done = await customer_line(
                    sim, turn, 1, history, teencode
                )
            except SimulatorError:
                run.aborted += 1
                return
            gaps = protocol.bursts[burst] if turn == 1 else ()
            seen = len(graph.returned[psid])
            posted = await path.burst(psid, _parts(text, len(gaps) + 1), gaps)
            sends = await path.settle(psid, seen)
            if not any(at > posted for at, _ in sends):
                # Nothing answered the last message (the bot went silent on
                # purpose, or after a refusal): no span to time, and the
                # customer has no reply to go on.
                run.silent_turns += 1
                return
            done_at = max(at for at, _ in sends)
            types = runner.types[psid]
            # Cold: posted before any reply of the run came back (at
            # concurrency 4 the first four conversations all start cold).
            cold = warm_at is None or posted < warm_at
            warm_at = done_at if warm_at is None else min(warm_at, done_at)
            run.spans.append(
                Span(
                    scenario.journey,
                    types[-1] if types else "unknown",
                    burst if turn == 1 else "single",
                    "cold" if cold else "warm",
                    done_at - posted,
                    len(sends),
                )
            )
            history += [("customer", text), ("shop", " ".join(t for _, t in sends))]
            if done:
                return

    try:
        for batch in batches(scenarios, concurrency, owners):
            if clear is not None:
                await clear()  # every earlier conversation is quiet by now
            async with asyncio.TaskGroup() as group:
                for psid, scenario in batch:
                    group.create_task(one(psid, scenario))
            run.conversations += len(batch)
    finally:
        stop.set()
        await loop
    return run


def batches(
    scenarios: Sequence[SimScenario], size: int, owners: set[str]
) -> list[list[tuple[str, SimScenario]]]:
    """Conversations ``size`` at a time, never two on one PSID in a batch.

    An owner keeps the PSID its order belongs to (the owner path, as in Tier
    2); a stranger gets a fresh one per conversation, which a stranger is
    anyway. Variants of an owner family share a PSID and so never overlap:
    at one PSID the debounce would merge their messages."""
    queue = [
        (s.caller_psid if s.caller_psid in owners else f"9{n:05d}{n:010d}", s)
        for n, s in enumerate(scenarios)
    ]
    out: list[list[tuple[str, SimScenario]]] = []
    while queue:
        batch: list[tuple[str, SimScenario]] = []
        for item in list(queue):
            if len(batch) < size and item[0] not in {p for p, _ in batch}:
                batch.append(item)
                queue.remove(item)
        out.append(batch)
    return out


def quantile(spans: Sequence[Span], q: float, weights: Mapping[str, float]) -> float:
    """The ``q`` quantile of the weighted mixture: each journey counts by its
    protocol weight, spread evenly over its spans (absent journeys drop out
    and the rest are renormalised)."""
    by = Counter(s.journey for s in spans)
    if unweighted := set(by) - set(weights):
        raise ValueError(f"spans of journeys the protocol does not weigh: {unweighted}")
    present = {j: w for j, w in weights.items() if by[j]}
    total = sum(present.values())
    if not spans or not total:
        raise ValueError("no span of a weighted journey")
    ordered = sorted(spans, key=lambda s: s.seconds)
    cumulative = 0.0
    for s in ordered:
        cumulative += present.get(s.journey, 0.0) / total / by[s.journey]
        if cumulative >= q - 1e-12:
            return s.seconds
    return ordered[-1].seconds


def results(run: LatencyRun, protocol: LatencyProtocol, path: Path) -> dict[str, Any]:
    """The latency run's JSON: blended and per-type numbers, the protocol digest,
    the burst and concurrency it ran at, and what it could not time."""
    spans = run.spans

    def stats(group: Sequence[Span]) -> dict[str, float]:
        xs = sorted(s.seconds for s in group)
        return {
            "n": len(xs),
            "p50_s": xs[len(xs) // 2],
            "p95_s": xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)],
        }

    def grouped(key: Callable[[Span], str]) -> dict[str, dict[str, float]]:
        out: dict[str, list[Span]] = defaultdict(list)
        for s in spans:
            out[key(s)].append(s)
        return {k: stats(v) for k, v in sorted(out.items())}

    return {
        "protocol": path.name,
        "weights": protocol.weights,
        "weights_rule": protocol.rule,
        "weights_source": protocol.source,
        "protocol_digest": digest(path),
        "burst": run.burst,
        "concurrency": run.concurrency,
        "conversations": run.conversations,
        "spans": len(spans),
        "aborted": run.aborted,
        "silent_turns": run.silent_turns,
        "send_profile": "simulated: " + protocol.send_profile.model_dump_json(),
        "blended_p50_s": quantile(spans, 0.50, protocol.weights),
        "blended_p95_s": quantile(spans, 0.95, protocol.weights),
        "targets": protocol.targets.model_dump(),
        "by_journey": grouped(lambda s: s.journey),
        "by_turn_type": grouped(lambda s: s.turn_type),
        "by_cache": grouped(lambda s: s.cache),
        "bursts": {
            name: sorted({s.replies for s in spans if s.burst == name})
            for name in sorted({s.burst for s in spans})
        },
    }


class LatencyFileError(ValueError):
    """A latency JSON that the Tier 2 report must not carry."""


def gated_p95(data: Mapping[str, Any], protocol_path: Path) -> float | None:
    """The blended p95 of a latency run's JSON, if it is the gated run: the
    frozen protocol as committed now (its digest), at ``GATED_LATENCY`` (a
    single burst at concurrency 1, s47). Any other run of the protocol gives
    None: it is reported, never gated. Not of the protocol: refused."""
    if data.get("protocol_digest") != digest(protocol_path):
        raise LatencyFileError("the latency run is not of the committed protocol")
    for key in ("burst", "concurrency", "blended_p95_s"):
        if key not in data:
            raise LatencyFileError(f"the latency run has no {key}")
    value = data["blended_p95_s"]
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise LatencyFileError(f"blended_p95_s is not a positive number: {value!r}")
    if (data["burst"], data["concurrency"]) != GATED_LATENCY:
        return None
    return float(value)
