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
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.api.app import create_app
from fashioncs.channels.graph import FakeGraph, GraphNotSent, GraphUnknown
from fashioncs.config import Settings
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.engine import create_session_factory
from fashioncs.db.guards import GLOBAL_SCOPE
from fashioncs.db.models import (
    Conversation,
    DraftOrder,
    HandoffTicket,
    InboundMessage,
    OutboundMessage,
    StaffAlert,
)
from fashioncs.db.retention import TranscriptWindows, purge_transcripts
from fashioncs.engine.gateway import RegistryWrites
from fashioncs.engine.run_types import Inbound, RunOutcome, StateConflict
from fashioncs.engine.runner import TurnRunner
from fashioncs.engine.state import decode
from fashioncs.engine.takeover import set_bot, take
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

    def contexts(self, conversation_id: str, inbound_hwm: int) -> ToolContext:
        return self.make_ctx(
            psid=FIXTURE_PSID,
            conversation_id=conversation_id,
            inbound_hwm=inbound_hwm,
            page_id=PAGE,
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


async def test_a_running_row_holds_back_the_next_message_of_its_chat(
    world: World,
) -> None:
    await world.say("m1", "chào shop")
    await world.say("m2", "shop ơi")

    first = await world.claim()
    assert first is not None
    assert first.message_id == "m1"
    assert await world.claim() is None  # m2 waits for m1
    await queue.finish(world.sessions, first, "done", world.clock())

    second = await world.claim()
    assert second is not None
    assert second.message_id == "m2"


async def test_a_deferred_row_lets_the_chat_go_on(world: World) -> None:
    await world.say("m1", "ok shop")
    await world.say("m2", "shop ơi")
    first = await world.claim()
    assert first is not None
    later = world.clock() + timedelta(hours=1)
    await queue.defer(world.sessions, first, later, "write")

    second = await world.claim()

    assert second is not None
    assert second.message_id == "m2"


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
