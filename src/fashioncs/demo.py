"""The offline walk-through: four scripted chats through the real stack (Phase 6).

``fashioncs demo`` posts each customer message as a signed Messenger webhook to
the real handler (in process: no server, no network), and the same process
loop as ``fashioncs run`` takes it from there: the queue worker runs the turn,
the sender sends the reply. Only the edges are stand-ins: ``FakeGraph`` takes
the replies instead of Meta, ``FakeLLM`` answers the one understanding call per
turn from a script, and the keyword fakes stand in for the indexed retrieval.
Everything the customer sees is rendered by the engine's code.

The chats: an order status lookup (a stranger verified by the phone tail), an
order captured and confirmed (a draft for staff), a complaint (a high-priority
ticket), and a staff reply from the Page Inbox that takes a chat, then the
release that gives it back. The output is the transcript and what staff see
(alerts and tickets: ids, kinds and priorities, never customer words).

Safety: the app secret, verify token and page token are made per run, never
read from ``.env``, and never printed. The demo has its own database
(``fashioncs_demo``: created, migrated and seeded when missing, never emptied)
on this machine only; each run uses a fresh page and fresh customers, so runs
never meet, and a run that drifts from its script (a model call it did not
script, a scripted reply that never came) stops with an error rather than
printing another path. It runs in ``simulator`` mode on its own clock,
starting after the synthetic world's history ends.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any

import httpx2
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from fashioncs.api.app import create_app
from fashioncs.channels.graph import FakeGraph
from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.data import spec
from fashioncs.data.generate import generate
from fashioncs.data.load import load_dataset
from fashioncs.db.conversations import conversation_id_for
from fashioncs.db.engine import create_engine, create_session_factory, warm_up
from fashioncs.db.models import HandoffTicket, StaffAlert
from fashioncs.engine.takeover import release
from fashioncs.engine.understanding import (
    EntitiesOutput,
    Intent,
    IntentScore,
    Sentiment,
    UnderstandingOutput,
)
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.sources import load_knowledge
from fashioncs.llm.fake import FakeLLM
from fashioncs.runtime import (
    build_contexts,
    build_jobs,
    build_runner,
    build_scheduler,
    build_sender,
    build_worker,
)
from fashioncs.scheduler import Scheduler
from fashioncs.tools.base import Ok, VerifiedCaller
from fashioncs.tools.fakes import FakePolicyLookup, FakeProductSearch
from fashioncs.tools.stock import CheckStockInput, StockStatus, check_stock

DEMO_DB = "fashioncs_demo"
# The demo's own database, or a test database (the integration tests).
DEMO_DATABASE = re.compile(r"fashioncs_demo|fashioncs_[a-z0-9_]{0,40}test")
# A database on this machine only: ``.env`` may name a shared server.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# The global turn cap (its maximum): every run starts at the same simulated
# instant, so all runs share one global budget window, and the demo is not
# a test of that cap. Each run has its own page, so the page caps still apply.
DEMO_GLOBAL_TURNS = 10_000_000
# Synthetic app ids: ours, and the staff app (the Settings default, the Page
# Inbox's id as recorded in docs/library-notes.md).
OUR_APP = "1000000000000001"
STAFF_APP = Settings.model_fields["messenger_staff_app_ids"].default[0]
# After the simulated history (18:00 Vietnam time on AS_OF): the world is quiet.
START = spec.vn_datetime(spec.AS_OF, time(19, 0))
# Past the debounce cap (``ingress_debounce_max_ms``): a message is due again.
SETTLE = timedelta(seconds=4)
STATUS_ORDER = "LS-90003"
CAPTURE_STYLE = "OT007"  # the quilted jacket in black, as the shop's tests use
STAFF_ID = "staff-demo"
WEBHOOK = "/webhooks/messenger"
# The capture's contact: a synthetic name, a number of the reserved test kind
# the dataset never hands out, and a street of the synthetic world.
CONTACT_NAME = "Minh"
CONTACT_PHONE = "0900000000"
CONTACT_ADDRESS = "1 Đường Số 1, Phường Bến Thành, Hồ Chí Minh"


class DemoDrift(RuntimeError):
    """The run left its script: what it would print is not the walk-through."""


class DemoRefused(ValueError):
    """The settings name a database the demo must not write to."""


@dataclass
class DemoClock:
    """The simulator's clock: it moves only when the demo moves it."""

    at: datetime

    def now(self) -> datetime:
        return self.at

    def __call__(self) -> datetime:
        return self.at

    def tick(self, delta: timedelta) -> None:
        self.at = self.at + delta


@dataclass
class Transcript:
    lines: list[str] = field(default_factory=list)

    def add(self, line: str = "") -> None:
        self.lines.append(line)


def demo_settings(run: str, database: str = DEMO_DB) -> Settings:
    """The demo's settings: its database, a fresh page, per-run secrets.

    The database connection comes from the usual settings; the channel and
    every secret are the run's own.
    """
    return Settings(
        app_mode="simulator",
        postgres_db=database,
        messenger_page_tokens={
            f"demo-page-{run}": SecretStr(secrets.token_urlsafe(24))
        },
        messenger_app_secret=SecretStr(secrets.token_urlsafe(32)),
        messenger_verify_token=SecretStr(secrets.token_urlsafe(16)),
        messenger_app_id=OUR_APP,
        messenger_staff_app_ids=(STAFF_APP,),
        budget_global_turns=DEMO_GLOBAL_TURNS,
    )


async def ensure_database(settings: Settings) -> None:
    """Create the demo database when missing; never drops or empties it."""
    name = settings.postgres_db
    if DEMO_DATABASE.fullmatch(name) is None:
        raise DemoRefused(f"the demo writes only to {DEMO_DB!r} or a *_test database")
    if settings.postgres_host not in LOOPBACK_HOSTS:
        raise DemoRefused("the demo writes only to a database on this machine")
    admin = create_async_engine(
        settings.database_url().set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        async with admin.connect() as conn:
            found = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": name},
            )
            if not found:
                # Checked against DEMO_DATABASE above (letters, digits, _):
                # CREATE DATABASE takes no bind parameters.
                await conn.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        await admin.dispose()


def migrate(settings: Settings) -> None:
    """Bring the demo database to head (the scripts, without the ini's loggers)."""
    config = Config()
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    config.attributes["settings"] = settings
    command.upgrade(config, "head")


# A reply to the bot's confirm ("ok shop") is understood with low confidence:
# the code, not the model, decides it is a plain yes to the shown draft.
UNSURE = 0.3
SURE = 0.9


def _said(
    intent: Intent,
    sentiment: Sentiment = "neutral",
    confidence: float = SURE,
    **entities: Any,
) -> UnderstandingOutput:
    return UnderstandingOutput(
        intents=[IntentScore(name=intent, confidence=confidence)],
        entities=EntitiesOutput(**entities),
        normalized_query=None,
        language="vi",
        address_form="unknown",
        sentiment=sentiment,
        injection_suspected=False,
    )


@dataclass(frozen=True, slots=True)
class Say:
    """A customer message, and the understanding the script gives it (None:
    the bot must not call the model, the chat is with staff)."""

    text: str
    understood: UnderstandingOutput | None


@dataclass(frozen=True, slots=True)
class StaffReply:
    """Staff answer in the Page Inbox: Meta echoes it to the webhook."""

    text: str


@dataclass(frozen=True, slots=True)
class Release:
    """Staff hand the chat back (``fashioncs staff release``)."""


Beat = Say | StaffReply | Release


@dataclass(frozen=True, slots=True)
class Scene:
    title: str
    beats: tuple[Beat, ...]


def scenes(size: str, phone_tail: str) -> list[Scene]:
    """The walk-through. ``size`` is in stock online; ``phone_tail`` is the
    status order's recipient's (synthetic) number's last four digits."""
    return [
        Scene(
            "Order status: a stranger asks about an order, verified by phone tail",
            (
                Say(
                    f"Shop ơi đơn {STATUS_ORDER} của mình tới đâu rồi?",
                    _said(Intent.ORDER_STATUS, order_id=STATUS_ORDER),
                ),
                Say(
                    f"4 số cuối là {phone_tail} nha",
                    _said(
                        Intent.ORDER_STATUS,
                        order_id=STATUS_ORDER,
                        phone_last4=phone_tail,
                    ),
                ),
            ),
        ),
        Scene(
            "Order capture: a draft, confirmed with a plain yes, goes to staff",
            (
                Say(
                    f"Đặt áo khoác chần bông size {size}",
                    _said(Intent.ORDER_CAPTURE, size=size),
                ),
                Say(
                    f"Mình tên {CONTACT_NAME}, sđt {CONTACT_PHONE}, "
                    f"địa chỉ {CONTACT_ADDRESS}",
                    _said(
                        Intent.ORDER_CAPTURE,
                        name=CONTACT_NAME,
                        phone=CONTACT_PHONE,
                        address=CONTACT_ADDRESS,
                    ),
                ),
                Say("ok shop", _said(Intent.OTHER, confidence=UNSURE)),
            ),
        ),
        Scene(
            "Complaint: a high-priority ticket, and the bot steps back",
            (
                Say(
                    "Áo mình nhận về bị rách đường may, shop xử lý sao đây?",
                    _said(Intent.COMPLAINT, sentiment="negative"),
                ),
            ),
        ),
        Scene(
            "Staff takeover: a reply in the Page Inbox silences the bot until release",
            (
                Say("Shop ơi", _said(Intent.SMALLTALK)),
                StaffReply("Chào bạn, mình là nhân viên shop, mình hỗ trợ bạn nhé"),
                Say("Dạ cảm ơn bạn", None),
                Release(),
                Say("Shop ơi cho mình hỏi thêm chút", _said(Intent.SMALLTALK)),
            ),
        ),
    ]


@dataclass
class Demo:
    """One run: its settings, its loop, its fakes, its page and customers."""

    run: str
    settings: Settings
    engine: AsyncEngine
    sessions: async_sessionmaker[Any]
    clock: DemoClock
    graph: FakeGraph
    llm: FakeLLM
    scheduler: Scheduler
    out: Transcript = field(default_factory=Transcript)
    expected_calls: int = 0
    _mid: int = 0

    @property
    def page(self) -> str:
        (page,) = self.settings.messenger_page_tokens
        return page

    def customer(self, n: int) -> str:
        return f"demo{self.run}c{n}"

    async def _post(self, event: dict[str, Any]) -> None:
        body = json.dumps(
            {"object": "page", "entry": [{"id": self.page, "messaging": [event]}]}
        ).encode()
        secret = self.settings.messenger_app_secret
        if secret is None:  # pragma: no cover - demo_settings always sets one
            raise DemoDrift("the demo has no app secret")
        digest = hmac.new(secret.get_secret_value().encode(), body, hashlib.sha256)
        app = create_app(self.settings, self.sessions, self.clock, configure=False)
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://demo") as c:
            answer = await c.post(
                WEBHOOK,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Hub-Signature-256": f"sha256={digest.hexdigest()}",
                },
            )
        if answer.status_code != httpx2.codes.OK:
            raise DemoDrift(f"the webhook answered {answer.status_code}")

    def _event(self, psid: str, message: dict[str, Any], echo: bool) -> dict[str, Any]:
        self._mid += 1
        page = {"id": self.page}
        user = {"id": psid}
        return {
            "sender": page if echo else user,
            "recipient": user if echo else page,
            "timestamp": int(self.clock().timestamp() * 1000),
            "message": {"mid": f"m_demo{self.run}_{self._mid}", **message},
        }

    async def _settle(self) -> None:
        """Let the debounce pass and run the loop until nothing is left to do."""
        self.clock.tick(SETTLE)
        await self.scheduler.drain()

    async def beat(self, psid: str, beat: Beat) -> None:
        sent = len(self.graph.sent)
        match beat:
            case Say(text=said, understood=understood):
                self.out.add(f"customer > {said}")
                if understood is not None:
                    self.expected_calls += 1
                await self._post(self._event(psid, {"text": said}, echo=False))
            case StaffReply(text=said):
                self.out.add(f"staff    > {said}   (Page Inbox)")
                message = {"is_echo": True, "app_id": int(STAFF_APP), "text": said}
                await self._post(self._event(psid, message, echo=True))
            case Release():
                conversation = conversation_id_for("messenger", self.page, psid)
                await release(self.sessions, conversation, STAFF_ID, self.clock())
                self.out.add(f"           (staff release the chat: {STAFF_ID})")
        await self._settle()
        replies = [m.text for m in self.graph.sent[sent:] if m.recipient_id == psid]
        for reply in replies:
            for i, line in enumerate(reply.splitlines()):
                self.out.add(f"{'bot      > ' if i == 0 else '           '}{line}")
        if isinstance(beat, Say) and not replies:
            if beat.understood is not None:  # a deferred turn, a budget refusal
                raise DemoDrift(f"no reply to {beat.text!r}")
            self.out.add("           (no reply: staff have the chat)")
        if len(self.llm.calls) != self.expected_calls:
            raise DemoDrift(
                f"{len(self.llm.calls)} model calls where the script has "
                f"{self.expected_calls}"
            )

    async def staff_view(self) -> None:
        """What staff see: alerts and tickets of this run's page."""
        async with self.sessions() as session:
            alerts = list(
                await session.scalars(
                    select(StaffAlert)
                    .where(StaffAlert.page_id == self.page)
                    .order_by(StaffAlert.alert_id)
                )
            )
            tickets = list(
                await session.scalars(
                    select(HandoffTicket)
                    .where(HandoffTicket.conversation_id.in_(self._conversations()))
                    .order_by(HandoffTicket.created_at)
                )
            )
        self.out.add("== Staff side: alerts and tickets (no customer words) ==")
        for a in alerts:
            self.out.add(f"alert   {a.priority:6} {a.kind}")
        for t in tickets:
            self.out.add(f"ticket  {t.priority:6} {t.reason}  {t.ticket_id}")

    def _conversations(self) -> list[str]:
        return [
            conversation_id_for("messenger", self.page, self.customer(n))
            for n in range(1, 5)
        ]


async def _capture_size(contexts: Callable[..., Any], page: str) -> str:
    """A size of the capture style that is in stock online in the seeded world."""
    caller = VerifiedCaller("messenger", page, "demo-stock-check")
    conversation = conversation_id_for("messenger", page, caller.channel_user_id)
    ctx = contexts(conversation, 0, caller)
    for size in ("M", "L", "S", "XL"):
        stock = await check_stock(
            CheckStockInput(sku=f"{CAPTURE_STYLE}-BLK-{size}"), ctx
        )
        if isinstance(stock, Ok) and stock.data.online_status is not StockStatus.OUT:
            return size
    raise DemoDrift(f"no {CAPTURE_STYLE} black size is in stock online")


async def run_demo(run: str | None = None, database: str = DEMO_DB) -> Transcript:
    """One full walk-through; the transcript it printed."""
    run = run or secrets.token_hex(8)  # 64 bits: runs never share ids
    settings = demo_settings(run, database)
    await ensure_database(settings)
    # Alembic runs its own event loop (migrations/env.py): in a thread of its own.
    await asyncio.to_thread(migrate, settings)
    knowledge = load_knowledge(settings.knowledge_dir)
    dataset = generate(knowledge)
    engine = create_engine(settings)
    try:
        await load_dataset(engine, dataset)  # a no-op when already loaded
        await warm_up(engine)
        sessions = create_session_factory(engine)
        clock = DemoClock(START)
        contexts = build_contexts(
            settings,
            sessions,
            knowledge,
            FakeProductSearch.from_dataset(dataset),
            FakePolicyLookup(),
            clock,
            "build-demo",
        )
        (page,) = settings.messenger_page_tokens
        order = next(
            o for o in dataset.tables["orders"] if o["order_id"] == STATUS_ORDER
        )
        size = await _capture_size(contexts, page)
        plan = scenes(size, order["recipient_phone"][-4:])
        # One queue, consumed in call order: the scenes run one after another.
        script = [
            beat.understood
            for scene in plan
            for beat in scene.beats
            if isinstance(beat, Say) and beat.understood is not None
        ]
        graph, llm = FakeGraph(), FakeLLM(script=list(script))
        teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
        runner = build_runner(settings, sessions, llm, contexts, teencode, clock)
        worker = build_worker(settings, sessions, runner, clock, graph)
        sender = build_sender(settings, sessions, graph, clock)
        scheduler = build_scheduler(
            settings, build_jobs(settings, sessions, worker, sender, clock)
        )
        demo = Demo(run, settings, engine, sessions, clock, graph, llm, scheduler)
        for n, scene in enumerate(plan, start=1):
            demo.out.add(f"== {n}. {scene.title} ==")
            for beat in scene.beats:
                await demo.beat(demo.customer(n), beat)
            demo.out.add()
        await demo.staff_view()
        return demo.out
    finally:
        await engine.dispose()
