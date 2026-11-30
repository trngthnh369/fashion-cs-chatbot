"""The webhook, the durable queue, the outbox and the replays, on the seeded world.

Keyless and offline: ``FakeLLM`` scripts the model, ``FakeGraph`` stands in for
the Send API, and the ASGI app runs in process (no server, no network).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.api.app import create_app
from fashioncs.channels.graph import FakeGraph, GraphNotSent, GraphUnknown
from fashioncs.channels.sender import (
    Typing,
    UnconfirmedLimits,
    report_unconfirmed,
)
from fashioncs.config import Settings
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.engine import create_session_factory
from fashioncs.db.guards import GLOBAL_SCOPE
from fashioncs.db.models import (
    BudgetTurn,
    Conversation,
    DraftOrder,
    HandoffTicket,
    InboundMessage,
    OutboundMessage,
    StaffAlert,
    Turn,
)
from fashioncs.db.retention import TranscriptWindows, purge_transcripts
from fashioncs.engine.gateway import RegistryWrites
from fashioncs.engine.run_types import (
    Inbound,
    LostLock,
    RunOutcome,
    StateConflict,
    Superseded,
)
from fashioncs.engine.runner import TurnRunner
from fashioncs.engine.state import decode
from fashioncs.engine.takeover import release, set_bot, staff_echo, take
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    UnderstandingOutput,
)
from fashioncs.guards.pre import GuardLimits
from fashioncs.ingress import queue
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.llm.budget import BudgetLimits
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import LLMRequest, LLMResult
from fashioncs.runtime import build_sender, build_worker
from fashioncs.tools.base import Err, ErrorCode, Ok, ToolContext, VerifiedCaller
from tool_support import FIXTURE_PSID, WORLD_NOW, ContextFactory

pytestmark = pytest.mark.integration

TEENCODE = load_teencode(
    Path(__file__).resolve().parents[2] / "knowledge" / "teencode.yaml"
)
PAGE = "page-1"
CONV = conversation_id_for("messenger", PAGE, FIXTURE_PSID)
# Made per run: no literal that looks like a credential lives in the repo.
SECRET = secrets.token_urlsafe(24)
VERIFY = "verify-token-for-tests"
CONTACT = "Lan, 0912345678, 12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh"
LEASE = timedelta(seconds=60)
CALLER = VerifiedCaller("messenger", PAGE, FIXTURE_PSID)


def _said(*intents: tuple[Intent, float], **entities: object) -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=n, confidence=c) for n, c in intents],
        entities=EntitiesOutput(**entities),  # type: ignore[arg-type]
        normalized_query=None,
        language="vi",
        address_form="unknown",
        sentiment="neutral",
        injection_suspected=False,
    )


def _hello() -> UnderstandingOutput:
    return _said((Intent.SMALLTALK, 0.9))


def _order(size: str) -> list[UnderstandingOutput]:
    return [
        _said((Intent.ORDER_CAPTURE, 0.9), size=size),
        _said(
            (Intent.ORDER_CAPTURE, 0.9),
            name="Lan",
            phone="0912345678",
            address="12 Lê Lợi, Phường Bến Thành, Hồ Chí Minh",
        ),
        _said((Intent.OTHER, 0.3)),
    ]


class NoModel:
    async def structured(self, request: LLMRequest, schema: Any) -> Any:
        raise AssertionError("an echo must never reach the model")

    async def text(self, request: LLMRequest) -> Any:
        raise AssertionError("an echo must never reach the model")

    async def tool_step(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("an echo must never reach the model")

    async def aclose(self) -> None:
        return None


class OpenBreaker:
    def is_open(self) -> bool:
        return True


@dataclass
class Clock:
    now: datetime = WORLD_NOW

    def __call__(self) -> datetime:
        return self.now

    def tick(self, delta: timedelta) -> None:
        self.now = self.now + delta


@dataclass
class World:
    engine: AsyncEngine
    settings: Settings
    make_ctx: ContextFactory
    clock: Clock = field(default_factory=Clock)
    graph: FakeGraph = field(default_factory=FakeGraph)

    @property
    def sessions(self) -> Any:
        return create_session_factory(self.engine)

    def contexts(
        self, conversation_id: str, inbound_hwm: int, caller: VerifiedCaller
    ) -> ToolContext:
        return self.make_ctx(
            psid=caller.channel_user_id,
            conversation_id=conversation_id,
            inbound_hwm=inbound_hwm,
            page_id=caller.page_id,
            now=self.clock.now,
        )

    def runner(
        self,
        *script: Any,
        llm: Any = None,
        breaker: Any = "llm",
        budget: BudgetLimits | None = None,
    ) -> TurnRunner:
        return TurnRunner(
            llm=llm if llm is not None else FakeLLM(script=list(script)),
            teencode=TEENCODE,
            sessions=self.sessions,
            contexts=self.contexts,
            clock=self.clock,
            limits=GuardLimits.from_settings(self.settings),
            budget=budget or BudgetLimits.from_settings(self.settings),
            held_retry=timedelta(seconds=60),
            held_bound=timedelta(minutes=30),
            breaker=breaker,
        )

    def worker(self, runner: Any) -> Any:  # a TurnRunner, or a stand-in
        return build_worker(self.settings, self.sessions, runner, self.clock)

    def sender(self) -> Any:
        return build_sender(self.settings, self.sessions, self.graph, self.clock)

    async def claim(self) -> queue.Claim | None:
        return await queue.claim(self.sessions, self.clock(), LEASE)

    async def alerts(self, kind: str) -> list[Any]:
        return await self.rows(StaffAlert, StaffAlert.kind == kind)

    async def post(
        self, body: bytes, signature: str | bytes | None = "good"
    ) -> httpx.Response:
        app = create_app(self.settings, self.sessions, self.clock, configure=False)
        headers: dict[str, Any] = {"Content-Type": "application/json"}
        if signature == "good":
            digest = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
            headers["X-Hub-Signature-256"] = f"sha256={digest}"
        elif signature is not None:
            headers["X-Hub-Signature-256"] = signature
        # A server answers an app error with the 500 the handler built.
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.post("/webhooks/messenger", content=body, headers=headers)

    async def say(self, mid: str, text: str) -> None:
        response = await self.post(_payload(_message(mid, text)))
        assert response.status_code == 200

    async def rows(self, model: Any, *where: Any) -> list[Any]:
        async with self.sessions() as session:
            return list(await session.scalars(select(model).where(*where)))

    async def count(self, model: Any) -> int:
        async with self.sessions() as session:
            return int(
                await session.scalar(select(func.count()).select_from(model)) or 0
            )


@pytest.fixture
def world(
    seeded_engine: AsyncEngine, settings: Settings, make_ctx: ContextFactory
) -> World:
    configured = settings.model_copy(
        update={
            "messenger_app_secret": SecretStr(SECRET),
            "messenger_verify_token": SecretStr(VERIFY),
            "messenger_page_tokens": {PAGE: SecretStr("page-token")},
            # No debounce here: the burst tests set their own.
            "ingress_debounce_ms": 0,
            "ingress_debounce_greeting_ms": 0,
            "ingress_debounce_max_ms": 0,
        }
    )
    return World(seeded_engine, configured, make_ctx)


def _message(mid: str, text: str | None = None, **extra: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"mid": mid, **extra}
    if text is not None:
        message["text"] = text
    return {
        "sender": {"id": FIXTURE_PSID},
        "recipient": {"id": PAGE},
        "message": message,
    }


def _echo(mid: str, metadata: str | None) -> dict[str, Any]:
    message: dict[str, Any] = {"mid": mid, "is_echo": True, "text": "x"}
    if metadata is not None:
        message["metadata"] = metadata
    return {
        "sender": {"id": PAGE},
        "recipient": {"id": FIXTURE_PSID},
        "message": message,
    }


def _payload(*events: dict[str, Any], page: str = PAGE) -> bytes:
    return json.dumps(
        {"object": "page", "entry": [{"id": page, "messaging": list(events)}]}
    ).encode()


async def _in_stock_size(make_ctx: ContextFactory) -> str:
    from fashioncs.tools.stock import CheckStockInput, StockStatus, check_stock

    ctx = make_ctx()
    for size in ("M", "L", "S", "XL"):
        stock = await check_stock(CheckStockInput(sku=f"OT007-BLK-{size}"), ctx)
        if isinstance(stock, Ok) and stock.data.online_status is not StockStatus.OUT:
            return size
    pytest.skip("no OT007 black size in stock online in the seeded world")


# --- the webhook -------------------------------------------------------------


async def test_the_handshake_returns_the_challenge_only_for_our_token(
    world: World,
) -> None:
    app = create_app(world.settings, world.sessions, world.clock, configure=False)
    transport = httpx.ASGITransport(app=app)
    query = {"hub.mode": "subscribe", "hub.challenge": "1158201444"}
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        ok = await c.get(
            "/webhooks/messenger", params={**query, "hub.verify_token": VERIFY}
        )
        bad = await c.get(
            "/webhooks/messenger", params={**query, "hub.verify_token": "x"}
        )

    assert (ok.status_code, ok.text) == (200, "1158201444")
    assert ok.headers["content-type"].startswith("text/plain")
    assert bad.status_code == 403


@pytest.mark.parametrize("signature", [None, "sha256=" + "0" * 64])
async def test_a_bad_signature_is_401_and_stores_nothing(
    world: World, signature: str | None
) -> None:
    response = await world.post(_payload(_message("m1", "chào shop")), signature)

    assert response.status_code == 401
    assert await world.count(InboundMessage) == 0


async def test_no_app_secret_refuses_every_delivery(world: World) -> None:
    world.settings = world.settings.model_copy(update={"messenger_app_secret": None})

    response = await world.post(_payload(_message("m1", "chào shop")))

    assert response.status_code == 401
    assert await world.count(InboundMessage) == 0


async def test_an_oversized_body_is_refused_while_reading(world: World) -> None:
    world.settings = world.settings.model_copy(update={"webhook_max_body_bytes": 1024})

    response = await world.post(_payload(_message("m1", "a" * 5000)))

    assert response.status_code == 413
    assert await world.count(InboundMessage) == 0


async def test_a_redelivery_stores_one_row(world: World) -> None:
    body = _payload(_message("m1", "chào shop"))

    first, again = await world.post(body), await world.post(body)

    assert (first.status_code, again.status_code) == (200, 200)
    (row,) = await world.rows(InboundMessage)
    assert (row.message_id, row.conversation_id, row.status) == ("m1", CONV, "pending")


async def test_a_signed_unusable_body_is_200_and_stores_nothing(world: World) -> None:
    response = await world.post(b"not json")

    assert response.status_code == 200
    assert await world.count(InboundMessage) == 0


async def test_a_page_outside_the_allow_list_is_dropped(world: World) -> None:
    response = await world.post(_payload(_message("m1", "chào"), page="page-x"))

    assert response.status_code == 200
    assert await world.count(InboundMessage) == 0


async def test_a_store_failure_is_500_so_the_platform_retries(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fashioncs.api import messenger

    async def broken(*args: Any) -> int:
        raise ConnectionError("db down")

    monkeypatch.setattr(messenger, "enqueue", broken)

    response = await world.post(_payload(_message("m1", "chào shop")))

    assert response.status_code == 500


# --- the worker and the sender -------------------------------------------------


async def test_a_message_is_answered_once_through_queue_and_outbox(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    worker, sender = world.worker(world.runner(_hello())), world.sender()

    assert await worker.run_once() == "done"
    assert await worker.run_once() is None
    assert await sender.run_once() == "sent"
    assert await sender.run_once() is None

    (sent,) = world.graph.sent
    (out,) = await world.rows(OutboundMessage)
    assert (sent.recipient_id, sent.metadata) == (FIXTURE_PSID, out.outbound_id)
    assert (out.status, out.text, out.platform_message_id) == ("sent", None, "m_fake_1")
    (row,) = await world.rows(InboundMessage)
    assert (row.status, row.text) == ("done", None)  # the turn holds the text


async def test_a_crash_after_the_turn_is_answered_once(world: World) -> None:
    await world.say("m1", "chào shop")
    runner = world.runner(_hello())
    crashed = await world.claim()
    assert crashed is not None
    await runner.handle(Inbound(CALLER, "m1", "chào shop"))  # then the worker died

    world.clock.tick(timedelta(seconds=61))  # its lease runs out
    assert await world.worker(runner).run_once() == "done"

    assert await world.count(OutboundMessage) == 1


async def test_the_same_row_run_twice_at_once_answers_once(world: World) -> None:
    await world.say("m1", "chào shop")
    runner = world.runner(_hello(), _hello())
    worker = world.worker(runner)
    claimed = await world.claim()
    assert claimed is not None

    await asyncio.gather(worker._message(claimed), worker._message(claimed))

    assert await world.count(OutboundMessage) == 1


async def test_an_echo_never_reaches_the_runner(world: World) -> None:
    await world.post(_payload(_echo("m9", None)))

    assert await world.worker(world.runner(llm=NoModel())).run_once() == "echo"
    assert await world.count(OutboundMessage) == 0


async def test_the_kill_switch_turned_on_in_flight_stops_the_send(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    await set_bot(world.sessions, GLOBAL_SCOPE, True, "staff-01", world.clock())

    assert await world.sender().run_once() == "suppressed"

    assert world.graph.calls == 0
    (out,) = await world.rows(OutboundMessage)
    assert (out.status, out.reason, out.text) == ("suppressed", "kill_switch", None)


async def test_a_staff_take_in_flight_stops_the_send(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    await take(world.sessions, CONV, "staff-01", world.clock())

    assert await world.sender().run_once() == "suppressed"
    assert world.graph.calls == 0


async def test_the_own_handoff_acknowledgement_is_sent_despite_its_takeover(
    world: World,
) -> None:
    complaint = _said((Intent.COMPLAINT, 0.95)).model_copy(
        update={"sentiment": "negative"}
    )
    await world.say("m1", "shop giao sai hàng, tôi rất bực")
    await world.worker(world.runner(complaint)).run_once()
    (chat,) = await world.rows(Conversation)
    assert chat.takeover  # the complaint handed the chat to staff

    assert await world.sender().run_once() == "sent"


async def test_a_reply_past_the_24_hour_window_is_not_sent(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.clock.tick(timedelta(hours=25))

    assert await world.sender().run_once() == "suppressed"
    (out,) = await world.rows(OutboundMessage)
    assert out.reason == "window"


async def test_a_page_without_a_token_is_never_sent_to(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.settings = world.settings.model_copy(update={"messenger_page_tokens": {}})

    assert await world.sender().run_once() == "suppressed"
    (out,) = await world.rows(OutboundMessage)
    assert out.reason == "page_not_allowed"


async def test_an_unknown_send_is_never_repeated_and_its_echo_reconciles_it(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphUnknown("timeout"))
    sender = world.sender()

    assert await sender.run_once() == "unknown"
    world.clock.tick(timedelta(minutes=5))
    assert await sender.run_once() is None  # never sent again
    (out,) = await world.rows(OutboundMessage)
    await world.post(_payload(_echo("m_echo", out.outbound_id)))
    assert await world.worker(world.runner(llm=NoModel())).run_once() == "echo"

    (out,) = await world.rows(OutboundMessage)
    assert (out.status, out.platform_message_id) == ("sent", "m_echo")
    assert len(world.graph.sent) == 1  # the one request that left


async def test_a_send_that_never_left_is_retried(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphNotSent("connect"))
    sender = world.sender()

    assert await sender.run_once() == "retry"
    assert await sender.run_once() is None  # not before its retry time
    world.clock.tick(timedelta(seconds=31))
    assert await sender.run_once() == "sent"


async def test_a_sender_lost_mid_request_leaves_the_row_unknown(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    sender = world.sender()
    ready = await sender._take()  # marked sending; then the process died
    assert ready is not None
    assert not isinstance(ready, str)

    world.clock.tick(timedelta(minutes=2))
    assert await sender.run_once() is None

    (out,) = await world.rows(OutboundMessage)
    assert (out.status, out.reason) == ("unknown", "sender_lost")


# --- replays and the held-write bound -------------------------------------------


async def _confirmed_order(world: World, runner: TurnRunner) -> None:
    size = await _in_stock_size(world.make_ctx)
    worker = world.worker(runner)
    for mid, text in (("m1", f"đặt áo khoác chần bông size {size}"), ("m2", CONTACT)):
        await world.say(mid, text)
        assert await worker.run_once() == "done"
    await world.say("m3", "ok shop")


async def test_a_held_write_is_replayed_then_handed_to_staff_after_the_bound(
    world: World,
) -> None:
    size = await _in_stock_size(world.make_ctx)
    runner = world.runner(*_order(size), breaker=OpenBreaker())
    await _confirmed_order(world, runner)
    worker = world.worker(runner)

    assert await worker.run_once() == "deferred"  # held: received, confirmed later
    assert await worker.run_once() is None  # not before its retry time
    world.clock.tick(timedelta(seconds=61))
    assert await worker.run_once() == "deferred"  # still held
    world.clock.tick(timedelta(minutes=31))
    assert await worker.run_once() == "done"  # past the bound: staff take it

    assert await world.count(DraftOrder) == 0
    (ticket,) = await world.rows(HandoffTicket)
    assert ticket.reason == "other"
    (chat,) = await world.rows(Conversation)
    assert decode(chat.state).commit is None
    texts = [o.text for o in await world.rows(OutboundMessage)]
    assert any(t and "sẽ xác nhận lại" in t for t in texts)
    assert any(t and "nhân viên" in t for t in texts)


@dataclass
class HookOnCall:
    inner: FakeLLM
    n: int
    hook: Any
    seen: int = 0

    async def structured[T: BaseModel](
        self, request: LLMRequest, schema: type[T]
    ) -> LLMResult[T]:
        self.seen += 1
        if self.seen == self.n:
            await self.hook()
        return await self.inner.structured(request, schema)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


async def test_a_kill_switch_outlasting_the_bound_hands_the_write_over_silently(
    world: World,
) -> None:
    size = await _in_stock_size(world.make_ctx)

    async def off() -> None:
        await set_bot(world.sessions, GLOBAL_SCOPE, True, "staff-01", world.clock())

    runner = world.runner(llm=HookOnCall(FakeLLM(script=_order(size)), 3, off))
    await _confirmed_order(world, runner)
    worker = world.worker(runner)

    assert await worker.run_once() == "deferred"  # held by the switch, silent
    world.clock.tick(timedelta(minutes=31))
    replies = await world.count(OutboundMessage)
    assert await worker.run_once() == "done"  # handed over with nothing said

    assert await world.count(HandoffTicket) == 1
    assert await world.count(OutboundMessage) == replies
    (chat,) = await world.rows(Conversation)
    assert decode(chat.state).commit is None


async def test_a_shared_budget_refusal_is_replayed_once_the_window_turns(
    world: World,
) -> None:
    from dataclasses import replace

    spent = replace(BudgetLimits.from_settings(world.settings), page_turns=1)
    await world.say("m0", "chào shop")
    first = world.worker(world.runner(_hello(), budget=spent))
    assert await first.run_once() == "done"  # the page's one turn
    await world.say("m1", "áo sơ mi còn size M không")

    refused = world.worker(world.runner(budget=spent))
    assert await refused.run_once() == "deferred"  # the template, then a replay
    world.clock.tick(timedelta(hours=1))  # the next window
    assert await world.worker(world.runner(_hello(), budget=spent)).run_once() == "done"

    texts = [o.text for o in await world.rows(OutboundMessage) if o.text]
    assert len(texts) == 3  # m0's reply, the template, then the replay's answer
    assert sum("phản hồi" in t for t in texts) == 1  # the template, once
    (row,) = await world.rows(InboundMessage, InboundMessage.message_id == "m1")
    assert (row.status, row.attempts, row.replays) == ("done", 1, 1)


async def test_a_replay_refused_again_is_silent_and_capped(world: World) -> None:
    from dataclasses import replace

    none_left = replace(BudgetLimits.from_settings(world.settings), page_turns=0)
    world.settings = world.settings.model_copy(update={"ingress_replay_max": 2})
    await world.say("m1", "áo sơ mi còn size M không")
    worker = world.worker(world.runner(budget=none_left))

    outcomes = [await worker.run_once()]
    for _ in range(2):  # every later window is spent too
        world.clock.tick(timedelta(hours=1))
        outcomes.append(await worker.run_once())

    assert outcomes == ["deferred", "deferred", "expired"]
    (row,) = await world.rows(InboundMessage)
    assert (row.status, row.reason, row.text) == ("expired", "replays", None)
    assert row.replays == 2  # exactly the cap: two replays, then it expired
    (alert,) = await world.alerts("replay_expired")  # never silent
    assert (alert.page_id, alert.failures) == (PAGE, 1)
    (out,) = await world.rows(OutboundMessage)  # the template, once
    assert out.text is not None
    assert "phản hồi" in out.text


# --- retention of queued text -----------------------------------------------------


async def test_queued_text_left_past_the_window_is_scrubbed(world: World) -> None:
    await world.say("m1", "Lan, 0912345678")
    world.clock.tick(timedelta(days=31))
    windows = TranscriptWindows(
        timedelta(days=30), timedelta(days=60), timedelta(days=30)
    )

    done = await purge_transcripts(
        world.sessions, world.clock(), windows, apply=True, by="staff-01"
    )

    assert done.queued.rows == 1
    (row,) = await world.rows(InboundMessage)
    assert (row.text, row.status, row.reason) == (None, "failed", "scrubbed")
    # Closed with its text: never run as an empty message.
    assert await world.worker(world.runner(llm=NoModel())).run_once() is None


async def test_a_row_a_worker_holds_keeps_its_text_through_retention(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    world.clock.tick(timedelta(days=31))
    assert await world.claim() is not None  # a worker is on it right now
    windows = TranscriptWindows(
        timedelta(days=30), timedelta(days=60), timedelta(days=30)
    )

    done = await purge_transcripts(
        world.sessions, world.clock(), windows, apply=True, by="staff-01"
    )

    assert done.queued.rows == 0
    (row,) = await world.rows(InboundMessage)
    assert (row.status, row.text) == ("processing", "chào shop")


# --- review fixes: header edge cases, queue counting, order, late results -------------


async def test_a_non_ascii_signature_is_refused_not_an_error(world: World) -> None:
    body = _payload(_message("m1", "chào shop"))

    response = await world.post(body, signature="sha256=\xe9".encode("latin-1"))

    assert response.status_code == 401
    assert await world.count(InboundMessage) == 0


async def test_a_non_ascii_declared_length_is_read_not_an_error(world: World) -> None:
    app = create_app(world.settings, world.sessions, world.clock, configure=False)
    body = _payload(_message("m1", "chào shop"))
    digest = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    headers = {
        "X-Hub-Signature-256": f"sha256={digest}",
        "Content-Length": "\xb2".encode("latin-1"),  # isdigit() is true, int() fails
    }
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        response = await c.post("/webhooks/messenger", content=body, headers=headers)

    assert response.status_code == 200
    assert await world.count(InboundMessage) == 1


async def test_a_burst_is_claimed_whole_and_a_later_message_waits(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    await world.say("m2", "shop ơi")

    first = await world.claim()
    assert first is not None
    assert (first.message_id, [p.message_id for p in first.parts]) == ("m2", ["m1"])
    await world.say("m3", "còn áo không")
    assert await world.claim() is None  # m3 waits for the burst's turn
    await queue.finish(world.sessions, first, "done", world.clock())

    second = await world.claim()
    assert second is not None
    assert (second.message_id, second.parts) == ("m3", ())
    rows = {r.message_id: r for r in await world.rows(InboundMessage)}
    assert (rows["m1"].status, rows["m1"].reason) == ("done", "burst")


async def test_a_deferred_replay_lets_the_chat_go_on(world: World) -> None:
    await world.say("m1", "ok shop")
    await world.say("m2", "shop ơi")
    first = await world.claim()
    assert first is not None
    later = world.clock() + timedelta(hours=1)
    await queue.defer(world.sessions, first, later, "write")
    await world.say("m3", "còn áo không")

    second = await world.claim()

    assert second is not None
    assert second.message_id == "m3"
    rows = {r.message_id: r for r in await world.rows(InboundMessage)}
    assert (rows["m1"].status, rows["m2"].status) == ("done", "deferred")


async def test_a_stale_owner_cannot_close_a_row_taken_over(world: World) -> None:
    await world.say("m1", "chào shop")
    stale = await world.claim()
    world.clock.tick(LEASE + timedelta(seconds=1))  # its lease ran out
    fresh = await world.claim()
    assert stale is not None
    assert fresh is not None

    assert not await queue.finish(world.sessions, stale, "done", world.clock())
    assert await queue.finish(world.sessions, fresh, "done", world.clock())


async def test_a_row_that_kills_its_worker_every_time_is_failed(world: World) -> None:
    await world.say("m1", "chào shop")
    for _ in range(world.settings.ingress_max_attempts):
        assert await world.claim() is not None  # then the worker died
        world.clock.tick(LEASE + timedelta(seconds=1))

    # The next claim gives up before the message reaches the model again.
    assert await world.worker(world.runner(llm=NoModel())).run_once() == "failed"

    (row,) = await world.rows(InboundMessage)
    assert (row.status, row.reason, row.text) == ("failed", "attempts", None)
    (alert,) = await world.alerts("inbound_failed")  # never silent
    assert (alert.page_id, alert.failures) == (PAGE, 1)
    await world.say("m2", "shop ơi")  # the chat itself goes on
    assert await world.worker(world.runner(_hello())).run_once() == "done"


@dataclass
class ConflictFirst:
    """A runner whose first turn loses a state race."""

    inner: TurnRunner
    raised: bool = False

    async def handle(self, inbound: Inbound) -> RunOutcome:
        if not self.raised:
            self.raised = True
            raise StateConflict(CONV)
        return await self.inner.handle(inbound)


async def test_a_refusal_after_a_conflict_still_sends_the_template(
    world: World,
) -> None:
    from dataclasses import replace

    none_left = replace(BudgetLimits.from_settings(world.settings), page_turns=0)
    await world.say("m1", "áo sơ mi còn size M không")
    worker = world.worker(ConflictFirst(world.runner(budget=none_left)))

    assert await worker.run_once() == "retry"  # the conflict
    world.clock.tick(timedelta(seconds=2))
    assert await worker.run_once() == "deferred"  # refused: the template

    (out,) = await world.rows(OutboundMessage)
    assert out.text is not None
    assert "phản hồi" in out.text


async def test_a_refusal_crashed_before_its_deferral_is_not_said_twice(
    world: World,
) -> None:
    from dataclasses import replace

    none_left = replace(BudgetLimits.from_settings(world.settings), page_turns=0)
    await world.say("m1", "áo sơ mi còn size M không")
    runner = world.runner(budget=none_left)
    assert await world.claim() is not None
    await runner.handle(Inbound(CALLER, "m1", "áo sơ mi còn size M không"))
    world.clock.tick(LEASE + timedelta(seconds=1))  # the worker died before defer

    assert await world.worker(runner).run_once() == "deferred"

    assert await world.count(OutboundMessage) == 1  # the template, once


@dataclass
class AlwaysHeld:
    """A runner whose write stays held and is never handed to staff."""

    clock: Clock
    abandoned: list[str] = field(default_factory=list)

    async def handle(self, inbound: Inbound) -> RunOutcome:
        at = self.clock() + timedelta(seconds=60)
        return RunOutcome("silent", CONV, retry="write", retry_at=at)

    async def abandon_write(self, inbound: Inbound) -> RunOutcome:
        self.abandoned.append(inbound.inbound_id)
        return RunOutcome("replied", CONV)


async def test_a_write_still_held_at_the_ceiling_goes_to_staff(world: World) -> None:
    await world.say("m1", "ok shop")
    runner = AlwaysHeld(world.clock)
    worker = world.worker(runner)

    assert await worker.run_once() == "deferred"
    world.clock.tick(timedelta(minutes=59))  # the ceiling: twice the 30-min bound
    assert await worker.run_once() == "deferred"
    assert runner.abandoned == []
    world.clock.tick(timedelta(minutes=2))
    assert await worker.run_once() == "done"

    assert runner.abandoned == ["m1"]
    (row,) = await world.rows(InboundMessage)
    assert (row.status, row.reason) == ("done", "held_ceiling")


async def _held_order(world: World) -> TurnRunner:
    """A confirmed order the breaker holds: the customer was told 'later'."""
    size = await _in_stock_size(world.make_ctx)
    runner = world.runner(*_order(size), breaker=OpenBreaker())
    await _confirmed_order(world, runner)
    assert await world.worker(runner).run_once() == "deferred"
    return runner


async def test_abandoning_a_held_write_opens_a_ticket_and_tells_the_customer(
    world: World,
) -> None:
    runner = await _held_order(world)

    await runner.abandon_write(Inbound(CALLER, "m3", "ok shop"))

    (ticket,) = await world.rows(HandoffTicket)
    assert ticket.reason == "other"
    (chat,) = await world.rows(Conversation)
    assert chat.takeover
    assert decode(chat.state).commit is None  # staff own the request now
    texts = [o.text for o in await world.rows(OutboundMessage) if o.text]
    assert "nhân viên" in texts[-1]


@dataclass
class NoHandoff:
    """The real write tools, except that no ticket can be written."""

    inner: Any

    async def create_draft_order(self, inp: Any) -> Any:
        return await self.inner.create_draft_order(inp)

    async def create_return_request(self, inp: Any) -> Any:
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: Any) -> Any:
        return Err(ErrorCode.UNAVAILABLE, True, "the ticket store is down")


async def test_abandoning_without_a_ticket_takes_the_chat_and_alerts_staff(
    world: World,
) -> None:
    runner = await _held_order(world)
    runner.writes = lambda ctx: NoHandoff(RegistryWrites(ctx))

    await runner.abandon_write(Inbound(CALLER, "m3", "ok shop"))

    assert await world.count(HandoffTicket) == 0
    (chat,) = await world.rows(Conversation)
    assert chat.takeover
    assert decode(chat.state).commit is None
    assert len(await world.alerts("handoff_failed")) == 1


@dataclass
class Boom:
    """A runner that fails every turn."""

    async def handle(self, inbound: Inbound) -> RunOutcome:
        raise RuntimeError("store down")


async def test_a_message_failing_every_try_alerts_staff_once(world: World) -> None:
    await world.say("m1", "chào shop")
    worker = world.worker(Boom())
    outcomes = []
    for _ in range(world.settings.ingress_max_attempts):
        outcomes.append(await worker.run_once())
        world.clock.tick(timedelta(minutes=2))

    assert outcomes[-1] == "failed"
    assert set(outcomes[:-1]) == {"retry"}
    (alert,) = await world.alerts("inbound_failed")
    assert alert.failures == 1


async def test_a_later_reply_waits_for_an_earlier_one_in_backoff(
    world: World,
) -> None:
    worker = world.worker(world.runner(_hello(), _hello()))
    for mid, text in (("m1", "chào shop"), ("m2", "shop ơi")):
        await world.say(mid, text)
        assert await worker.run_once() == "done"
    world.graph.failures.append(GraphNotSent("connect"))
    sender = world.sender()

    assert await sender.run_once() == "retry"  # the first reply backs off
    assert await sender.run_once() is None  # the second does not overtake it
    world.clock.tick(timedelta(seconds=31))
    assert [await sender.run_once(), await sender.run_once()] == ["sent", "sent"]

    rows = sorted(await world.rows(OutboundMessage), key=lambda r: r.seq)
    assert [s.metadata for s in world.graph.sent] == [r.outbound_id for r in rows]


async def _lapsed(world: World) -> Any:
    """A send whose lease ran out while its request was still open."""
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    sender = world.sender()
    ready = await sender._take()
    assert ready is not None
    assert not isinstance(ready, str)
    world.clock.tick(timedelta(minutes=2))
    assert await sender.run_once() is None  # the row turned unknown meanwhile
    return sender, ready


async def test_a_late_result_settles_a_send_whose_lease_ran_out(world: World) -> None:
    sender, ready = await _lapsed(world)

    assert await sender._close(ready, "sent", None, "m_late") == "sent"

    (out,) = await world.rows(OutboundMessage)
    assert (out.status, out.platform_message_id) == ("sent", "m_late")


async def test_a_late_never_sent_result_fails_the_row_instead_of_retrying(
    world: World,
) -> None:
    sender, ready = await _lapsed(world)

    assert await sender._never_left(ready, "connect") == "failed"

    (out,) = await world.rows(OutboundMessage)
    assert (out.status, out.reason) == ("failed", "connect")


async def test_an_echo_naming_another_customer_does_not_reconcile(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphUnknown("timeout"))
    assert await world.sender().run_once() == "unknown"
    (out,) = await world.rows(OutboundMessage)
    other = _echo("m_echo", out.outbound_id)
    other["recipient"] = {"id": "psid-someone-else"}

    await world.post(_payload(other))
    assert await world.worker(world.runner(llm=NoModel())).run_once() == "echo"

    (out,) = await world.rows(OutboundMessage)
    assert out.status == "unknown"


# --- slice 2: debounce, supersede, the held lease and the fence ---------------------


def _bursty(world: World, **extra: Any) -> None:
    """The plan's debounce: 800 ms, 2 s while only greetings, capped at 3 s."""
    world.settings = world.settings.model_copy(
        update={
            "ingress_debounce_ms": 800,
            "ingress_debounce_greeting_ms": 2000,
            "ingress_debounce_max_ms": 3000,
            **extra,
        }
    )


def _ms(n: int) -> timedelta:
    return timedelta(milliseconds=n)


def _asked(llm: FakeLLM) -> list[str]:
    """What each model call was given, as text."""
    return [str(request) for request, _ in llm.calls]


async def test_a_quick_burst_is_answered_by_one_turn(world: World) -> None:
    _bursty(world)
    for mid, text, gap in (
        ("m1", "shop ơi", 0),
        ("m2", "mẫu XK41 còn size M không", 400),
        ("m3", "hoặc mẫu XK42 cũng được", 500),
    ):
        world.clock.tick(_ms(gap))
        await world.say(mid, text)
    llm = FakeLLM(script=[_hello()])
    worker = world.worker(world.runner(llm=llm))

    world.clock.tick(_ms(799))  # 799 ms after the last message
    assert await worker.run_once() is None
    world.clock.tick(_ms(1))
    assert await worker.run_once() == "done"

    assert await world.count(OutboundMessage) == 1
    (asked,) = _asked(llm)
    assert "XK41" in asked
    assert "XK42" in asked
    statuses = {r.message_id: r.status for r in await world.rows(InboundMessage)}
    assert statuses == {"m1": "done", "m2": "done", "m3": "done"}


async def test_a_greeting_alone_waits_longer_and_a_question_ends_the_wait(
    world: World,
) -> None:
    _bursty(world)
    worker = world.worker(world.runner(_hello()))
    await world.say("m1", "shop ơi")

    world.clock.tick(_ms(1500))  # past 800 ms, but only a greeting so far
    assert await worker.run_once() is None
    await world.say("m2", "áo này còn không")
    world.clock.tick(_ms(800))

    assert await worker.run_once() == "done"  # the question's 800 ms, not 2 s


async def test_a_burst_never_waits_past_the_cap(world: World) -> None:
    _bursty(world)
    worker = world.worker(world.runner(_hello()))
    for n in range(5):  # a message every 700 ms keeps the burst going
        await world.say(f"m{n}", f"câu {n}")
        if n < 4:
            world.clock.tick(_ms(700))
            assert await worker.run_once() is None

    world.clock.tick(_ms(200))  # 3 s after the first message

    assert await worker.run_once() == "done"
    assert await world.count(OutboundMessage) == 1


async def test_a_message_arriving_mid_turn_restarts_it_with_both(
    world: World,
) -> None:
    _bursty(world)

    async def second() -> None:
        world.clock.tick(_ms(700))  # m2 at 1.5 s, while m1's turn runs
        await world.say("m2", "mẫu XK42 nha")

    inner = FakeLLM(script=[_hello(), _hello(), _hello()])
    runner = world.runner(llm=HookOnCall(inner, 1, second))
    worker = world.worker(runner)
    await world.say("m1", "áo sơ mi còn size M không")
    world.clock.tick(_ms(800))

    assert await worker.run_once() == "done"  # superseded once, then answered
    assert await world.count(OutboundMessage) == 1
    assert "XK42" in _asked(inner)[-1]
    assert "XK42" not in _asked(inner)[0]
    world.clock.tick(_ms(1500))  # m3 at 3 s: the next turn
    await world.say("m3", "giao trong ngày được không")
    world.clock.tick(_ms(800))
    assert await worker.run_once() == "done"

    assert await world.count(OutboundMessage) == 2
    assert len(inner.calls) == 3  # one superseded attempt, nothing lost
    statuses = {r.status for r in await world.rows(InboundMessage)}
    assert statuses == {"done"}
    assert await world.count(BudgetTurn) == 2  # the rerun was the same turn


async def test_no_recompute_left_means_the_newer_message_is_the_next_turn(
    world: World,
) -> None:
    _bursty(world, turn_recompute_max=0)

    async def second() -> None:
        await world.say("m2", "mẫu XK42 nha")

    inner = FakeLLM(script=[_hello(), _hello()])
    worker = world.worker(world.runner(llm=HookOnCall(inner, 1, second)))
    await world.say("m1", "áo sơ mi còn size M không")
    world.clock.tick(_ms(800))

    assert await worker.run_once() == "done"
    world.clock.tick(_ms(800))
    assert await worker.run_once() == "done"

    assert await world.count(OutboundMessage) == 2
    assert "XK42" not in _asked(inner)[0]


async def test_past_the_deadline_a_newer_message_waits_for_the_next_turn(
    world: World,
) -> None:
    _bursty(world)

    async def late() -> None:
        world.clock.tick(timedelta(seconds=13))  # the turn ran past 12 s
        await world.say("m2", "mẫu XK42 nha")

    inner = FakeLLM(script=[_hello(), _hello()])
    worker = world.worker(world.runner(llm=HookOnCall(inner, 1, late)))
    await world.say("m1", "áo sơ mi còn size M không")
    world.clock.tick(_ms(800))

    assert await worker.run_once() == "done"
    assert await world.count(OutboundMessage) == 1
    assert "XK42" not in _asked(inner)[0]
    world.clock.tick(_ms(800))
    assert await worker.run_once() == "done"
    assert await world.count(OutboundMessage) == 2


async def _three(world: World) -> None:
    for mid, text in (
        ("m1", "shop ơi"),
        ("m2", "mẫu XK41"),
        ("m3", "còn size M không"),
    ):
        await world.say(mid, text)


async def test_a_burst_crashed_after_its_turn_is_answered_once(world: World) -> None:
    await _three(world)
    runner = world.runner(_hello())
    claimed = await world.claim()
    assert claimed is not None
    worker = world.worker(runner)
    await runner.handle(worker._inbound(claimed, None))  # then the worker died
    world.clock.tick(LEASE + timedelta(seconds=1))

    assert await worker.run_once() == "done"

    assert await world.count(OutboundMessage) == 1
    assert {r.status for r in await world.rows(InboundMessage)} == {"done"}


async def test_a_burst_back_from_a_conflict_is_answered_once(world: World) -> None:
    await _three(world)
    worker = world.worker(ConflictFirst(world.runner(_hello())))

    assert await worker.run_once() == "retry"
    world.clock.tick(timedelta(seconds=2))
    assert await worker.run_once() == "done"

    assert await world.count(OutboundMessage) == 1


async def test_a_refused_burst_is_replayed_as_one_turn(world: World) -> None:
    from dataclasses import replace

    spent = replace(BudgetLimits.from_settings(world.settings), page_turns=1)
    await world.say("m0", "chào shop")
    assert await world.worker(world.runner(_hello(), budget=spent)).run_once() == "done"
    await _three(world)

    assert await world.worker(world.runner(budget=spent)).run_once() == "deferred"
    world.clock.tick(timedelta(hours=1))  # the next window
    llm = FakeLLM(script=[_hello()])
    assert await world.worker(world.runner(llm=llm, budget=spent)).run_once() == "done"
    assert await world.worker(world.runner(llm=NoModel())).run_once() is None

    texts = [o.text for o in await world.rows(OutboundMessage) if o.text]
    assert len(texts) == 3  # m0's reply, one template, one answer for the burst
    (asked,) = _asked(llm)
    assert "XK41" in asked


async def test_a_correction_after_yes_restarts_the_turn_before_any_write(
    world: World,
) -> None:
    size = await _in_stock_size(world.make_ctx)
    other = "L" if size != "L" else "M"

    async def correction() -> None:
        await world.say("m4", f"à khoan, lấy size {other}")

    script = [*_order(size), _said((Intent.ORDER_CAPTURE, 0.9), size=other)]
    runner = world.runner(llm=HookOnCall(FakeLLM(script=script), 3, correction))
    await _confirmed_order(world, runner)  # m3 is the "ok"

    assert await world.worker(runner).run_once() == "done"

    assert await world.count(DraftOrder) == 0  # the stale size was never written
    (chat,) = await world.rows(Conversation)
    state = decode(chat.state)
    assert state.commit is None
    assert state.order is not None
    assert other in str(state.order)


@dataclass
class Slow:
    """A turn that takes four lease-halves while other workers keep trying."""

    world: World
    seen: list[Any] = field(default_factory=list)

    async def handle(self, inbound: Inbound) -> RunOutcome:
        step = timedelta(seconds=10)
        for _ in range(4):
            self.world.clock.tick(step)
            await self._renewed_past(step)
        self.seen.append(await self.world.claim())  # another worker tries
        return RunOutcome("silent", CONV)

    async def _renewed_past(self, step: timedelta) -> None:
        """Wait (real time, bounded) for a renewal after the clock moved.

        Before it, the 20 s lease ends one ``step`` after the new time; after
        it, a full lease after. Waiting on the row, not on a fixed sleep,
        keeps a slow database round-trip from letting two steps pass between
        renewals (the test then failed with ``lease_lost`` on a loaded host).
        """
        async with asyncio.timeout(5):
            while True:
                (row,) = await self.world.rows(InboundMessage)
                if row.lease_until and row.lease_until > self.world.clock() + step:
                    return
                await asyncio.sleep(0.01)


def _renewing(world: World, runner: Any) -> Any:
    from dataclasses import replace

    worker = world.worker(runner)
    worker.limits = replace(worker.limits, renew_every=_ms(10))
    return worker


async def test_the_lease_is_renewed_while_a_turn_runs(world: World) -> None:
    await world.say("m1", "chào shop")
    runner = Slow(world)

    assert await _renewing(world, runner).run_once() == "done"

    assert runner.seen == [None]  # 40 s in, the 20 s lease was still ours


@dataclass
class Stolen:
    """A turn during which another worker takes the chat over."""

    world: World
    finished: bool = False

    async def handle(self, inbound: Inbound) -> RunOutcome:
        async with self.world.sessions.begin() as session:
            await session.execute(update(InboundMessage).values(claim_token="other"))
        await asyncio.sleep(0.2)
        self.finished = True
        return RunOutcome("silent", CONV)


async def test_a_lost_hold_cancels_the_turn_and_writes_nothing(world: World) -> None:
    await world.say("m1", "chào shop")
    runner = Stolen(world)

    assert await _renewing(world, runner).run_once() == "lost"

    assert not runner.finished
    (row,) = await world.rows(InboundMessage)
    assert (row.status, row.claim_token) == ("processing", "other")


async def test_a_turn_that_lost_its_hold_saves_no_reply(world: World) -> None:
    async def steal() -> None:
        async with world.sessions.begin() as session:
            await session.execute(update(InboundMessage).values(claim_token="other"))

    await world.say("m1", "chào shop")
    runner = world.runner(llm=HookOnCall(FakeLLM(script=[_hello()]), 1, steal))

    assert await world.worker(runner).run_once() == "lost"

    assert await world.count(OutboundMessage) == 0
    (chat,) = await world.rows(Conversation)
    assert decode(chat.state).handled_seq == 0


@dataclass
class ScriptedFence:
    """A fence that fails at its n-th check only, as the real one would.

    ``LostLock`` counts every check (after the model, each save, each write);
    ``Superseded`` only the checks that may restart the turn (after the model,
    right before a write, the plain reply's save).
    """

    at: int
    error: Exception
    seen: int = 0

    async def check(self, session: Any, supersede: bool) -> None:
        if isinstance(self.error, Superseded) and not supersede:
            return
        self.seen += 1
        if self.seen == self.at:
            raise self.error


async def test_the_reply_save_itself_is_fenced(world: World) -> None:
    runner = world.runner(_hello())
    fence = ScriptedFence(2, LostLock(CONV))  # passes after the model, fails at save

    with pytest.raises(LostLock):
        await runner.handle(Inbound(CALLER, "m1", "chào shop", fence=fence))

    assert await world.count(OutboundMessage) == 0
    (chat,) = await world.rows(Conversation)
    assert decode(chat.state).handled_seq == 0


async def test_a_supersede_at_the_commit_point_writes_no_draft(world: World) -> None:
    size = await _in_stock_size(world.make_ctx)
    runner = world.runner(*_order(size))
    await _confirmed_order(world, runner)  # m3 is the "ok", still queued
    fence = ScriptedFence(2, Superseded(CONV))  # after the model, then here

    with pytest.raises(Superseded):
        await runner.handle(Inbound(CALLER, "m3", "ok shop", fence=fence))

    assert await world.count(DraftOrder) == 0
    (chat,) = await world.rows(Conversation)
    assert decode(chat.state).commit is not None  # saved first, never lost


# --- slice 2 review fixes -------------------------------------------------------------


@dataclass
class Sleeper:
    """A turn that takes a while, and says whether it finished or was cancelled."""

    seconds: float = 0.3
    finished: bool = False
    cancelled: bool = False
    started: asyncio.Event = field(default_factory=asyncio.Event)

    async def handle(self, inbound: Inbound) -> RunOutcome:
        self.started.set()
        try:
            await asyncio.sleep(self.seconds)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.finished = True
        return RunOutcome("silent", CONV)


async def test_a_renewal_that_cannot_run_cancels_the_turn(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*args: Any) -> bool:
        raise ConnectionError("database away")

    monkeypatch.setattr(queue, "renew", broken)
    await world.say("m1", "chào shop")
    runner = Sleeper()

    assert await _renewing(world, runner).run_once() == "lost"

    assert (runner.finished, runner.cancelled) == (False, True)
    (row,) = await world.rows(InboundMessage)
    assert row.status == "processing"  # no defer: the lease runs out instead


async def test_a_cancelled_worker_takes_its_turn_down_with_it(world: World) -> None:
    await world.say("m1", "chào shop")
    runner = Sleeper(seconds=5)
    job = asyncio.ensure_future(world.worker(runner).run_once())
    # Wait for the turn itself, not a fixed 0.2 s: on a Docker shared with
    # other projects the claim alone took longer, and the cancel landed
    # before the turn began (2026-11-30 full run).
    await asyncio.wait_for(runner.started.wait(), timeout=10)

    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job

    assert (runner.finished, runner.cancelled) == (False, True)


async def test_a_full_burst_is_not_restarted_for_a_newer_message(
    world: World,
) -> None:
    for n in range(queue.MAX_BURST):
        await world.say(f"m{n}", f"câu {n}")

    async def newer() -> None:
        await world.say("m-late", "mẫu XK42 nha")

    inner = FakeLLM(script=[_hello(), _hello()])
    worker = world.worker(world.runner(llm=HookOnCall(inner, 1, newer)))

    assert await worker.run_once() == "done"
    assert len(inner.calls) == 1  # nothing could join: no wasted rerun
    assert await worker.run_once() == "done"  # the newer message's own turn
    assert await world.count(OutboundMessage) == 2


class AlwaysLost:
    async def check(self, session: Any, supersede: bool) -> None:
        raise LostLock(CONV)


async def test_a_job_that_lost_the_chat_opens_no_ticket(world: World) -> None:
    runner = await _held_order(world)

    with pytest.raises(LostLock):
        await runner.abandon_write(Inbound(CALLER, "m3", "ok shop", fence=AlwaysLost()))

    assert await world.count(HandoffTicket) == 0
    (chat,) = await world.rows(Conversation)
    assert not chat.takeover
    assert decode(chat.state).commit is not None  # still the new holder's


async def test_a_turn_that_resumed_an_intent_is_not_restarted(world: World) -> None:
    await _held_order(world)  # m3's write is held by the open breaker

    async def newer() -> None:
        await world.say("m5", "mẫu XK42 nha")

    inner = FakeLLM(script=[_hello(), _hello()])
    runner = world.runner(llm=HookOnCall(inner, 1, newer), breaker=None)
    await world.say("m4", "cảm ơn shop")

    assert await world.worker(runner).run_once() == "done"  # m4: resume, then talk

    # The resume ran a commit step (here the newer message aborts the stale
    # write): whatever it did is not repeated by a restart.
    assert len(inner.calls) == 1
    assert await world.count(OutboundMessage) >= 1


async def test_a_job_that_lost_the_chat_raises_no_alert(world: World) -> None:
    await world.say("m1", "chào shop")
    claimed = await world.claim()
    assert claimed is not None
    async with world.sessions.begin() as session:
        await session.execute(update(InboundMessage).values(claim_token="other"))

    assert (
        await world.worker(world.runner(llm=NoModel()))._give_up(claimed, "attempts")
        == "failed"
    )

    assert await world.alerts("inbound_failed") == []


async def test_a_superseded_yes_shows_the_confirmation_again(world: World) -> None:
    size = await _in_stock_size(world.make_ctx)
    thanks = _said((Intent.SMALLTALK, 0.9))
    runner = world.runner(*_order(size), thanks)
    await _confirmed_order(world, runner)  # m3 is the "ok", still queued
    (before,) = [o.text for o in await world.rows(OutboundMessage) if o.text][-1:]
    fence = ScriptedFence(2, Superseded(CONV))  # right before the write
    with pytest.raises(Superseded):
        await runner.handle(Inbound(CALLER, "m3", "ok shop", fence=fence))
    await world.say("m4", "cảm ơn shop")  # the message that superseded it

    assert await world.worker(runner).run_once() == "done"  # the burst m3 + m4

    assert await world.count(DraftOrder) == 0  # the stale "ok" wrote nothing
    reply = [o.text for o in await world.rows(OutboundMessage) if o.text][-1]
    summary = before.split(" Bạn trả lời")[0]  # the draft as it was confirmed
    assert reply.startswith(summary)  # shown again, unchanged
    assert "xác nhận lần nữa" in reply  # and a fresh yes asked for
    (chat,) = await world.rows(Conversation)
    state = decode(chat.state)
    assert state.commit is None
    assert state.pending_ask is not None  # a fresh yes is asked for


# --- slice 3: platform facts from the docs (docs/library-notes.md) --------------------


async def test_typing_on_is_shown_when_a_turn_starts(world: World) -> None:
    await world.say("m1", "chào shop")
    worker = build_worker(
        world.settings, world.sessions, world.runner(_hello()), world.clock, world.graph
    )

    assert await worker.run_once() == "done"

    (action,) = world.graph.actions
    assert (action.recipient_id, action.action) == (FIXTURE_PSID, "typing_on")


async def test_no_typing_bubble_where_the_bot_may_not_answer(world: World) -> None:
    await world.say("m1", "chào shop")
    await set_bot(world.sessions, GLOBAL_SCOPE, True, "staff-01", world.clock())
    worker = build_worker(
        world.settings, world.sessions, world.runner(), world.clock, world.graph
    )

    await worker.run_once()

    assert world.graph.actions == []


async def test_a_failed_typing_bubble_never_stops_the_turn(world: World) -> None:
    await world.say("m1", "chào shop")
    world.settings = world.settings.model_copy(
        update={"messenger_page_tokens": {PAGE: SecretStr("")}}  # the fake refuses
    )
    worker = build_worker(
        world.settings, world.sessions, world.runner(_hello()), world.clock, world.graph
    )

    assert await worker.run_once() == "done"
    assert world.graph.actions == []
    assert await world.count(OutboundMessage) == 1


async def _unknown_reply(world: World) -> OutboundMessage:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphUnknown("timeout"))
    assert await world.sender().run_once() == "unknown"
    (out,) = await world.rows(OutboundMessage)
    return out


def _app_echo(mid: str, metadata: str, app_id: int) -> dict[str, Any]:
    echo = _echo(mid, metadata)
    echo["message"]["app_id"] = app_id
    return echo


async def test_only_our_apps_echo_reconciles_a_reply(world: World) -> None:
    world.settings = world.settings.model_copy(update={"messenger_app_id": "1234567"})
    out = await _unknown_reply(world)
    inbox = 263902037430900  # the Page Inbox's app (docs/library-notes.md)

    await world.post(_payload(_app_echo("m_inbox", out.outbound_id, inbox)))
    assert await world.worker(world.runner(llm=NoModel())).run_once() == "echo"
    (row,) = await world.rows(OutboundMessage)
    assert row.status == "unknown"  # someone else's echo settles nothing

    await world.post(_payload(_app_echo("m_ours", out.outbound_id, 1234567)))
    assert await world.worker(world.runner(llm=NoModel())).run_once() == "echo"
    (row,) = await world.rows(OutboundMessage)
    assert (row.status, row.platform_message_id) == ("sent", "m_ours")


async def test_a_burst_reaches_the_runner_in_platform_order(world: World) -> None:
    from fashioncs.db.operations import INBOUND_ROLE

    later = {**_message("m2", "mẫu XK42 nha"), "timestamp": 1763802002000}
    first = {**_message("m1", "mẫu XK41 còn không"), "timestamp": 1763802001000}
    await world.post(_payload(later, first))  # a retried delivery, out of order
    llm = FakeLLM(script=[_hello()])

    assert await world.worker(world.runner(llm=llm)).run_once() == "done"

    turns = await world.rows(Turn, Turn.role == INBOUND_ROLE)
    texts = [t.text for t in sorted(turns, key=lambda t: t.seq)]
    assert texts == ["mẫu XK41 còn không", "mẫu XK42 nha"]
    (asked,) = _asked(llm)
    assert asked.index("XK41") < asked.index("XK42")


async def test_a_rate_limited_send_waits_as_long_as_the_platform_says(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(
        GraphNotSent("graph_613_2534040", retry_after=timedelta(minutes=5))
    )
    sender = world.sender()

    assert await sender.run_once() == "retry"
    world.clock.tick(timedelta(minutes=4))  # past our own 30 s, inside theirs
    assert await sender.run_once() is None
    world.clock.tick(timedelta(minutes=1, seconds=1))
    assert await sender.run_once() == "sent"


async def test_a_platform_wait_is_honoured_only_up_to_our_bound(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.settings = world.settings.model_copy(
        update={"graph_rate_limit_wait_max_seconds": 120}
    )
    world.graph.failures.append(
        GraphNotSent("graph_613_2534040", retry_after=timedelta(hours=20))
    )
    sender = world.sender()

    assert await sender.run_once() == "retry"
    world.clock.tick(timedelta(minutes=2, seconds=1))  # our bound, not their 20 h
    assert await sender.run_once() == "sent"


async def test_a_typing_check_that_fails_is_logged_not_raised(world: World) -> None:
    def broken() -> Any:
        raise ConnectionError("database gone")

    typing = Typing(
        broken,  # type: ignore[arg-type]
        world.graph,
        world.settings.messenger_page_tokens,
        timedelta(hours=24),
        world.clock,
    )

    shown = await typing.start(PAGE, CONV, FIXTURE_PSID, world.clock())

    assert shown is False  # and nothing raised into the turn
    assert world.graph.actions == []


async def test_no_typing_bubble_while_staff_hold_the_chat(world: World) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    await take(world.sessions, CONV, "staff-01", world.clock())
    await world.say("m2", "shop ơi")
    worker = build_worker(
        world.settings, world.sessions, world.runner(), world.clock, world.graph
    )

    await worker.run_once()

    assert world.graph.actions == []


# --- slice 4: takeover from staff echoes, unconfirmed replies ----------------------

OUR_APP = 1234567
INBOX_APP = 263902037430900  # the Page Inbox's app (unverified, docs/library-notes.md)


def _staff_echo(
    mid: str, app_id: int | None = INBOX_APP, at: datetime | None = None
) -> dict[str, Any]:
    echo = _echo(mid, None)  # a staff reply carries no metadata of ours
    if app_id is not None:
        echo["message"]["app_id"] = app_id
    if at is not None:
        echo["timestamp"] = int(at.timestamp() * 1000)
    return echo


def _our_app(world: World) -> None:
    world.settings = world.settings.model_copy(
        update={"messenger_app_id": str(OUR_APP)}
    )


async def _chat(world: World) -> Conversation:
    (chat,) = await world.rows(Conversation, Conversation.conversation_id == CONV)
    return chat


async def _answered(world: World) -> None:
    """The customer wrote and the bot's reply went out."""
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    assert await world.sender().run_once() == "sent"


async def _echoed(world: World, event: dict[str, Any]) -> None:
    await world.post(_payload(event))
    assert await world.worker(world.runner(llm=NoModel())).run_once() == "echo"


async def test_a_staff_reply_in_the_inbox_takes_the_chat(world: World) -> None:
    _our_app(world)
    await _answered(world)

    await _echoed(world, _staff_echo("m_staff"))

    chat = await _chat(world)
    assert (chat.takeover, chat.takeover_source) == (True, "staff")
    assert chat.takeover_by == f"app-{INBOX_APP}"
    await world.say("m2", "còn hàng không")
    await world.worker(world.runner(llm=NoModel())).run_once()
    assert await world.count(OutboundMessage) == 1  # the bot stays silent


@pytest.mark.parametrize(
    "echo",
    [
        "our app, our id",  # the normal echo of a reply we sent
        "our app, before its id was stored",  # the echo raced the send's answer
        "staff app, our platform id",  # whoever claims it, the message is ours
        "our app, no id",  # our app wrote it, whatever it is
    ],
)
async def test_our_own_echo_never_takes_the_chat(world: World, echo: str) -> None:
    _our_app(world)
    await _answered(world)
    (out,) = await world.rows(OutboundMessage)
    event = {
        "our app, our id": _app_echo("m_e", out.outbound_id, OUR_APP),
        "our app, before its id was stored": _app_echo(
            "m_unseen", out.outbound_id, OUR_APP
        ),
        "staff app, our platform id": _staff_echo(out.platform_message_id),
        "our app, no id": _staff_echo("m_e", app_id=OUR_APP),
    }[echo]

    await _echoed(world, event)

    assert (await _chat(world)).takeover is False


async def test_an_echo_naming_no_app_takes_nothing_and_staff_hear_of_it(
    world: World,
) -> None:
    _our_app(world)
    await _answered(world)

    await _echoed(world, _staff_echo("m_who", app_id=None))
    await _echoed(world, _staff_echo("m_who2", app_id=None))

    assert (await _chat(world)).takeover is False
    (alert,) = await world.alerts("echo_unattributed")
    assert (alert.page_id, alert.failures, alert.priority) == (PAGE, 2, "high")


async def test_our_app_listed_as_staff_by_mistake_still_never_takes(
    world: World,
) -> None:
    _our_app(world)
    world.settings = world.settings.model_copy(
        update={"messenger_staff_app_ids": (str(INBOX_APP), str(OUR_APP))}
    )
    await _answered(world)

    await _echoed(world, _staff_echo("m_e", app_id=OUR_APP))  # not in our outbox

    assert (await _chat(world)).takeover is False


async def test_another_apps_message_takes_nothing(world: World) -> None:
    _our_app(world)
    await _answered(world)

    await _echoed(world, _staff_echo("m_broadcast", app_id=5550001))  # a CRM tool

    assert (await _chat(world)).takeover is False
    assert await world.alerts("echo_unattributed") == []


async def test_a_forged_id_of_ours_never_hides_a_staff_reply(world: World) -> None:
    _our_app(world)
    await _answered(world)
    (out,) = await world.rows(OutboundMessage)

    # Any app can set metadata: naming our reply does not make the message ours.
    await _echoed(world, _app_echo("m_staff", out.outbound_id, INBOX_APP))

    assert (await _chat(world)).takeover is True


async def test_our_platform_id_counts_only_for_its_own_customer(world: World) -> None:
    _our_app(world)
    await _answered(world)
    (out,) = await world.rows(OutboundMessage)
    other = "psid-someone-else"
    echo = _staff_echo(out.platform_message_id)
    echo["recipient"]["id"] = other

    await _echoed(world, echo)

    taken = await world.rows(
        Conversation,
        Conversation.conversation_id == conversation_id_for("messenger", PAGE, other),
    )
    assert [c.takeover for c in taken] == [True]


async def test_without_our_app_id_the_outbox_alone_decides(world: World) -> None:
    await _answered(world)  # no messenger_app_id: dev and tests only

    await _echoed(world, _staff_echo("m_staff", app_id=None))

    chat = await _chat(world)
    assert (chat.takeover, chat.takeover_by) == (True, "page-echo")


async def test_a_staff_echo_withholds_a_reply_not_yet_sent(world: World) -> None:
    _our_app(world)
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()  # the reply is pending

    await _echoed(world, _staff_echo("m_staff"))

    assert await world.sender().run_once() == "suppressed"
    assert world.graph.sent == []


async def test_a_staff_echo_answers_a_handed_off_customer(world: World) -> None:
    from fashioncs.guards.stale import sweep

    _our_app(world)
    await _answered(world)
    async with world.sessions.begin() as session:  # a handoff: no staff yet
        await session.execute(
            update(Conversation)
            .where(Conversation.conversation_id == CONV)
            .values(
                takeover=True,
                takeover_source="handoff",
                takeover_at=world.clock(),
                takeover_seq=1,
            )
        )

    later = world.clock() + timedelta(seconds=30)  # staff answer the handoff
    await _echoed(world, _staff_echo("m_staff", at=later))

    assert (await _chat(world)).takeover_by == f"app-{INBOX_APP}"
    limits = GuardLimits.from_settings(world.settings)
    result = await sweep(world.sessions, world.clock() + timedelta(days=1), limits)
    assert (result.stale, result.escalated) == (0, 0)  # staff answered


async def test_a_staff_echo_keeps_whoever_holds_the_chat(world: World) -> None:
    _our_app(world)
    await _answered(world)
    await take(world.sessions, CONV, "staff-01", world.clock())

    later = world.clock() + timedelta(seconds=30)
    await _echoed(world, _staff_echo("m_staff", at=later))

    chat = await _chat(world)
    assert (chat.takeover, chat.takeover_by) == (True, "staff-01")
    assert [t.inbound_id for t in await world.rows(Turn, Turn.role == "staff")] == [
        "m_staff"
    ]


async def test_an_old_echo_after_a_new_handoff_answers_nothing(world: World) -> None:
    _our_app(world)
    await _answered(world)
    old = world.clock()
    world.clock.tick(timedelta(minutes=1))
    await take(world.sessions, CONV, "staff-01", world.clock())
    await release(world.sessions, CONV, "staff-01", world.clock())
    world.clock.tick(timedelta(minutes=1))
    await take(world.sessions, CONV, "staff-02", world.clock())  # taken again

    await _echoed(world, _staff_echo("m_late", at=old))  # sent before all that

    assert await world.rows(Turn, Turn.role == "staff") == []
    assert (await _chat(world)).takeover_by == "staff-02"


async def test_an_echo_of_unknown_age_never_undoes_a_release(world: World) -> None:
    _our_app(world)
    await _answered(world)
    await take(world.sessions, CONV, "staff-01", world.clock())
    await release(world.sessions, CONV, "staff-01", world.clock())

    await _echoed(world, _staff_echo("m_when"))  # no platform timestamp

    assert (await _chat(world)).takeover is False


async def test_an_echo_older_than_the_release_never_takes_again(world: World) -> None:
    _our_app(world)
    await _answered(world)
    before = world.clock()
    world.clock.tick(timedelta(minutes=1))
    await take(world.sessions, CONV, "staff-01", world.clock())
    await release(world.sessions, CONV, "staff-01", world.clock())
    released = world.clock()

    await _echoed(world, _staff_echo("m_late", at=before))  # delivered late
    assert (await _chat(world)).takeover is False

    world.clock.tick(timedelta(minutes=1))
    await _echoed(world, _staff_echo("m_new", at=released + timedelta(seconds=30)))
    assert (await _chat(world)).takeover is True


async def test_staff_who_write_first_find_the_chat_theirs(world: World) -> None:
    _our_app(world)

    await _echoed(world, _staff_echo("m_staff"))  # no conversation yet

    assert (await _chat(world)).takeover is True
    await world.say("m1", "dạ em chào chị")
    await world.worker(world.runner(llm=NoModel())).run_once()
    assert await world.count(OutboundMessage) == 0


async def test_a_staff_echo_handled_twice_is_recorded_once(world: World) -> None:
    await _answered(world)
    sender = ("messenger", PAGE, FIXTURE_PSID)
    now = world.clock()
    ahead = now + timedelta(minutes=1)  # the platform's clock runs ahead of ours

    first = await staff_echo(world.sessions, CONV, sender, "m_s", "x", ahead, now)
    await release(world.sessions, CONV, "staff-01", now)
    again = await staff_echo(world.sessions, CONV, sender, "m_s", "x", ahead, now)

    assert (first, again) == ("taken", "repeat")
    assert (await _chat(world)).takeover is False  # the release stands
    staff_turns = await world.rows(Turn, Turn.role == "staff")
    assert [t.inbound_id for t in staff_turns] == ["m_s"]


async def _report(world: World, after: timedelta) -> int:
    limits = UnconfirmedLimits.from_settings(world.settings)
    return await report_unconfirmed(world.sessions, world.clock() + after, limits)


async def test_an_unknown_reply_no_echo_confirms_is_reported_once(world: World) -> None:
    await _unknown_reply(world)

    assert await _report(world, timedelta(minutes=9)) == 0  # its echo may come
    assert await _report(world, timedelta(minutes=11)) == 1
    assert await _report(world, timedelta(minutes=12)) == 0  # counted once

    (alert,) = await world.alerts("reply_unconfirmed")
    assert (alert.page_id, alert.failures, alert.priority) == (PAGE, 1, "high")


async def test_unconfirmed_replies_on_a_page_share_one_counting_alert(
    world: World,
) -> None:
    await _unknown_reply(world)
    await world.say("m2", "còn hàng không")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphUnknown("timeout"))
    assert await world.sender().run_once() == "unknown"

    assert await _report(world, timedelta(minutes=11)) == 2

    (alert,) = await world.alerts("reply_unconfirmed")
    assert alert.failures == 2


async def test_an_echo_still_confirms_a_reported_reply(world: World) -> None:
    out = await _unknown_reply(world)
    assert await _report(world, timedelta(minutes=11)) == 1

    await _echoed(world, _echo("m_late", out.outbound_id))

    (row,) = await world.rows(OutboundMessage)
    assert row.status == "sent"


async def test_a_reply_its_echo_confirmed_is_never_reported(world: World) -> None:
    out = await _unknown_reply(world)
    await _echoed(world, _echo("m_ok", out.outbound_id))

    assert await _report(world, timedelta(hours=1)) == 0
    assert await world.alerts("reply_unconfirmed") == []


async def _another_unknown_reply(world: World, mid: str) -> None:
    await world.say(mid, "còn hàng không")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphUnknown("timeout"))
    assert await world.sender().run_once() == "unknown"


async def test_an_acknowledged_alert_never_swallows_a_later_reply(
    world: World,
) -> None:
    from fashioncs.db.operations import acknowledge_alert

    await _unknown_reply(world)
    assert await _report(world, timedelta(minutes=11)) == 1
    (first,) = await world.alerts("reply_unconfirmed")
    async with world.sessions.begin() as session:
        assert await acknowledge_alert(
            session, first.alert_id, "staff-01", world.clock()
        )

    await _another_unknown_reply(world, "m2")
    assert await _report(world, timedelta(minutes=11)) == 1

    alerts = await world.alerts("reply_unconfirmed")
    assert sorted((a.status, a.failures) for a in alerts) == [("acked", 1), ("open", 1)]


async def test_the_wait_counts_from_when_the_result_became_unknown(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    await world.worker(world.runner(_hello())).run_once()
    world.graph.failures.append(GraphNotSent("graph_2"))
    sender = world.sender()
    assert await sender.run_once() == "retry"
    world.clock.tick(timedelta(minutes=20))  # retried late: written long ago
    world.graph.failures.append(GraphUnknown("timeout"))
    assert await sender.run_once() == "unknown"

    assert await _report(world, timedelta(minutes=5)) == 0  # its echo may come
    assert await _report(world, timedelta(minutes=11)) == 1


async def test_a_reply_left_unknown_by_older_code_is_reported_too(world: World) -> None:
    out = await _unknown_reply(world)
    async with world.sessions.begin() as session:  # finished before migration 0019
        await session.execute(
            update(OutboundMessage)
            .where(OutboundMessage.outbound_id == out.outbound_id)
            .values(unknown_at=None)
        )

    assert await _report(world, timedelta(minutes=11)) == 1


async def test_staff_can_list_the_chats_an_alert_stands_for(world: World) -> None:
    from fashioncs.db.outbox import reported_unconfirmed

    await _unknown_reply(world)
    await _another_unknown_reply(world, "m2")
    assert await _report(world, timedelta(minutes=11)) == 2

    async with world.sessions() as session:
        listed = await reported_unconfirmed(session, PAGE, 10)
        other_page = await reported_unconfirmed(session, "page-2", 10)

    assert {r.conversation_id for r in listed} == {CONV}
    assert len(listed) == 2
    assert other_page == []


# --- slice 5: each chat's tools act for that chat's customer ----------------------


async def test_each_chat_gets_its_own_customer_as_the_caller(world: World) -> None:
    status = _said((Intent.ORDER_STATUS, 0.9), order_id="LS-90003")
    stranger = _message("m_s", "đơn LS-90003 tới đâu rồi")
    stranger["sender"]["id"] = "1111111111111111"  # not the order's owner
    await world.say("m_o", "đơn LS-90003 tới đâu rồi")  # the owner
    await world.post(_payload(stranger))
    worker = world.worker(world.runner(status, status))

    assert await worker.run_once() == "done"
    assert await worker.run_once() == "done"
    sender = world.sender()
    assert await sender.run_once() == "sent"
    assert await sender.run_once() == "sent"

    replies = {m.recipient_id: m.text for m in world.graph.sent}
    assert "LS-90003 đang được giao" in replies[FIXTURE_PSID]
    assert "4 số cuối" in replies["1111111111111111"]  # learns nothing
