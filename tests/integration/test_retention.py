"""The retention jobs on the test database: dry run, apply, and what stays."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.db.budget import Scope, consume_turn, reserve
from fashioncs.db.conversations import (
    conversation_id_for,
    customer_history,
    insert_inbound,
    insert_reply,
    insert_staff_reply,
    locked_conversation,
)
from fashioncs.db.engine import create_session_factory
from fashioncs.db.models import (
    BudgetTurn,
    BudgetWindow,
    Conversation,
    DraftOrder,
    HandoffTicket,
    Turn,
)
from fashioncs.db.retention import (
    Purged,
    TranscriptWindows,
    purge_ledger,
    purge_transcripts,
)
from fashioncs.engine.drafts import OrderDraft
from fashioncs.engine.memory import EMPTY
from fashioncs.engine.state import (
    CommitIntent,
    decode,
    draft_version,
    encode,
    state_of,
)
from fashioncs.engine.takeover import close_ticket
from fashioncs.llm.budget import GLOBAL_SCOPE
from tool_support import WORLD_NOW

pytestmark = pytest.mark.integration

SENDER = ("messenger", "page-1", "psid-retention")
CONV = conversation_id_for(*SENDER)
OLD = WORLD_NOW - timedelta(days=40)
RECENT = WORLD_NOW - timedelta(days=1)
MONTH = timedelta(days=30)
MAXIMUM = timedelta(days=60)
WINDOWS = TranscriptWindows(MONTH, MAXIMUM, MONTH)
WEEK = timedelta(days=7)
HOUR = timedelta(hours=1)
STAFF = "staff-01"


async def _turns(engine: AsyncEngine) -> list[Turn]:
    async with create_session_factory(engine)() as session:
        rows = await session.scalars(
            select(Turn).where(Turn.conversation_id == CONV).order_by(Turn.seq)
        )
        return list(rows)


async def _chat(engine: AsyncEngine) -> None:
    sessions = create_session_factory(engine)
    async with sessions.begin() as session:
        await locked_conversation(session, CONV, SENDER, OLD)
        await insert_inbound(session, CONV, "m1", "Lan, 0912345678, 12 Lê Lợi", OLD)
        await insert_reply(session, CONV, "Dạ shop ghi nhận", OLD)
        await insert_inbound(session, CONV, "m2", "còn size M không shop", RECENT)


async def test_a_dry_run_counts_old_turns_and_changes_nothing(
    seeded_engine: AsyncEngine,
) -> None:
    await _chat(seeded_engine)
    sessions = create_session_factory(seeded_engine)

    dry = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=False)

    assert dry.turns == Purged(2, False)
    texts = [t.text for t in await _turns(seeded_engine)]
    assert texts == [
        "Lan, 0912345678, 12 Lê Lợi",
        "Dạ shop ghi nhận",
        "còn size M không shop",
    ]


async def test_apply_scrubs_old_text_and_keeps_every_row(
    seeded_engine: AsyncEngine,
) -> None:
    await _chat(seeded_engine)
    sessions = create_session_factory(seeded_engine)

    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    assert done.turns == Purged(2, True)
    turns = await _turns(seeded_engine)
    assert [(t.seq, t.text, t.text_purged_at) for t in turns] == [
        (1, None, WORLD_NOW),
        (2, None, WORLD_NOW),
        (3, "còn size M không shop", None),
    ]
    again = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)
    assert again.turns == Purged(0, True)


async def test_a_scrubbed_chat_keeps_its_seq_and_its_duplicate_check(
    seeded_engine: AsyncEngine,
) -> None:
    await _chat(seeded_engine)
    sessions = create_session_factory(seeded_engine)
    await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    async with sessions.begin() as session:
        history = await customer_history(session, CONV, 4, 10)
        redelivered = await insert_inbound(session, CONV, "m1", "again", WORLD_NOW)
        fresh = await insert_inbound(session, CONV, "m3", "chào shop", WORLD_NOW)

    assert history == ["còn size M không shop"]  # the scrubbed message is gone
    assert not redelivered.new  # its inbound id still dedupes
    assert fresh.seq == 4  # the seq goes on after the scrubbed rows


async def test_the_cutoff_is_strict_and_staff_turns_are_scrubbed_too(
    seeded_engine: AsyncEngine,
) -> None:
    sessions = create_session_factory(seeded_engine)
    cutoff = WORLD_NOW - MONTH
    async with sessions.begin() as session:
        await locked_conversation(session, CONV, SENDER, OLD)
        await insert_staff_reply(session, CONV, OLD)
        await insert_inbound(session, CONV, "m1", "đúng mốc", cutoff)

    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    assert done.turns == Purged(1, True)
    staff, at_cutoff = await _turns(seeded_engine)
    assert (staff.text, staff.text_purged_at) == (None, WORLD_NOW)
    assert at_cutoff.text == "đúng mốc"  # exactly at the cutoff: still kept


async def test_text_and_its_purge_marker_stay_in_step(
    seeded_engine: AsyncEngine,
) -> None:
    sessions = create_session_factory(seeded_engine)
    async with sessions.begin() as session:
        await locked_conversation(session, CONV, SENDER, OLD)
    bad = Turn(
        turn_id=f"{CONV}-1",
        conversation_id=CONV,
        seq=1,
        role="customer",
        text=None,
        created_at=OLD,
    )

    with pytest.raises(IntegrityError, match="ck_turns_text_purged"):
        async with sessions.begin() as session:
            session.add(bad)


def _scopes() -> tuple[Scope, ...]:
    return (
        Scope(f"conversation:{CONV}", Decimal("1"), timedelta(hours=24)),
        Scope("page:page-1", Decimal("10"), HOUR, 100),
        Scope(GLOBAL_SCOPE, Decimal("100"), HOUR, 1000),
    )


async def _rows(engine: AsyncEngine, model: Any) -> list[Any]:
    async with create_session_factory(engine)() as session:
        return list(await session.scalars(select(model)))


async def test_the_ledger_job_deletes_old_windows_and_keeps_the_running_ones(
    seeded_engine: AsyncEngine,
) -> None:
    sessions = create_session_factory(seeded_engine)
    for at, seq in ((OLD, 1), (WORLD_NOW, 2)):
        await consume_turn(sessions, CONV, seq, _scopes(), at)
        await reserve(sessions, _scopes(), Decimal("0.01"), at)

    dry = await purge_ledger(sessions, WORLD_NOW, WEEK, apply=False)

    assert (dry.windows, dry.turns) == (Purged(3, False), Purged(1, False))
    assert len(await _rows(seeded_engine, BudgetWindow)) == 6

    done = await purge_ledger(sessions, WORLD_NOW, WEEK, apply=True, by=STAFF)

    assert (done.windows, done.turns) == (Purged(3, True), Purged(1, True))
    kept = await _rows(seeded_engine, BudgetWindow)
    assert {w.window_start > WORLD_NOW - WEEK for w in kept} == {True}
    assert {w.reserved_usd for w in kept} == {Decimal("0.01")}  # nothing reset
    (turn,) = await _rows(seeded_engine, BudgetTurn)
    assert turn.inbound_seq == 2


CONTACT = OrderDraft(
    version=2, name="Lan", phone="0912345678", street="12 Lê Lợi", city="HCM"
)


async def _conversation(
    engine: AsyncEngine, user: str, updated: Any, **state: Any
) -> str:
    sender = ("messenger", "page-1", user)
    conv = conversation_id_for(*sender)
    sessions = create_session_factory(engine)
    async with sessions.begin() as session:
        row = await locked_conversation(session, conv, sender, updated)
        saved = state_of(EMPTY).model_copy(update=state)
        row.state = encode(saved)
        row.draft_version = draft_version(saved)  # as save_state keeps it
        row.updated_at = updated
    return conv


async def _state(engine: AsyncEngine, conv: str) -> tuple[Any, int, int]:
    async with create_session_factory(engine)() as session:
        row = await session.get(Conversation, conv)
        assert row is not None
        return decode(row.state), row.state_version, row.draft_version


async def test_an_idle_state_loses_its_personal_data_and_a_saved_write_stays(
    seeded_engine: AsyncEngine,
) -> None:
    intent = CommitIntent(
        kind="draft_order",
        payload={"customer": {"name": "Lan"}},
        key="k",
        version=1,
        inbound_hwm=1,
        inbound_seq=1,
    )
    idle = await _conversation(
        seeded_engine, "idle", OLD, order=CONTACT, height_cm=170, order_id="LS-1"
    )
    held = await _conversation(seeded_engine, "held", OLD, order=CONTACT, commit=intent)
    recent = await _conversation(seeded_engine, "recent", RECENT, order=CONTACT)
    sessions = create_session_factory(seeded_engine)

    dry = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=False)

    assert (dry.states, dry.kept_writes) == (Purged(1, False), 1)
    assert (await _state(seeded_engine, idle))[0].order == CONTACT

    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    assert (done.states, done.kept_writes) == (Purged(1, True), 1)
    scrubbed, version, drafted = await _state(seeded_engine, idle)
    assert (scrubbed.order, scrubbed.height_cm, scrubbed.order_id) == (None, None, None)
    assert version == 1  # a turn that loaded the old state cannot save over it
    assert drafted == 0  # no draft left to compare at a commit point
    assert (await _state(seeded_engine, held))[0].commit == intent
    assert (await _state(seeded_engine, recent))[0].order == CONTACT


async def test_an_applied_run_must_name_who_ran_it(seeded_engine: AsyncEngine) -> None:
    sessions = create_session_factory(seeded_engine)

    with pytest.raises(ValueError, match="names who ran it"):
        await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True)
    with pytest.raises(ValueError, match="names who ran it"):
        await purge_ledger(sessions, WORLD_NOW, WEEK, apply=True)


async def _ticket(
    engine: AsyncEngine, conv: str, status: str = "open", n: int = 0
) -> str:
    ticket_id = f"TK-{conv[-8:].upper()}{n}"
    async with create_session_factory(engine).begin() as session:
        session.add(
            HandoffTicket(
                ticket_id=ticket_id,
                conversation_id=conv,
                idempotency_key=f"key-{conv}-{n}",
                reason="customer_request",
                priority="normal",
                summary="Khách cần nhân viên.",
                draft_id=None,
                transcript_ref=f"conversation:{conv}@1",
                status=status,
                created_at=OLD,
            )
        )
    return ticket_id


async def _turn_at(engine: AsyncEngine, user: str, at: Any) -> str:
    sender = ("messenger", "page-1", user)
    conv = conversation_id_for(*sender)
    async with create_session_factory(engine).begin() as session:
        await locked_conversation(session, conv, sender, at)
        await insert_inbound(session, conv, "m1", "Lan, 0912345678", at)
    return conv


async def test_an_open_ticket_keeps_its_transcript_until_the_maximum(
    seeded_engine: AsyncEngine,
) -> None:
    held = await _turn_at(seeded_engine, "held", OLD)  # 40 days: under the maximum
    forced = await _turn_at(seeded_engine, "forced", WORLD_NOW - timedelta(days=70))
    closed = await _turn_at(seeded_engine, "closed", OLD)
    await _ticket(seeded_engine, held)
    await _ticket(seeded_engine, forced)
    await _ticket(seeded_engine, closed, status="closed")
    sessions = create_session_factory(seeded_engine)

    dry = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=False)

    assert (dry.turns, dry.held_for_ticket, dry.forced) == (Purged(2, False), 1, 1)

    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    assert (done.turns, done.held_for_ticket, done.forced) == (Purged(2, True), 1, 1)
    async with sessions() as session:
        ours = select(Turn).where(Turn.conversation_id.in_([held, forced, closed]))
        texts = {t.conversation_id: t.text for t in await session.scalars(ours)}
    assert texts == {held: "Lan, 0912345678", forced: None, closed: None}


async def _text_of(engine: AsyncEngine, conv: str) -> str | None:
    async with create_session_factory(engine)() as session:
        return await session.scalar(
            select(Turn.text).where(Turn.conversation_id == conv)
        )


async def test_closing_a_ticket_ends_its_transcript_hold(
    seeded_engine: AsyncEngine,
) -> None:
    conv = await _turn_at(seeded_engine, "closing", OLD)
    ticket = await _ticket(seeded_engine, conv)
    sessions = create_session_factory(seeded_engine)
    await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)
    assert await _text_of(seeded_engine, conv) is not None  # held while open

    closed = await close_ticket(sessions, ticket, STAFF, WORLD_NOW)
    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    assert closed == "done"
    assert done.held_for_ticket == 0
    assert await _text_of(seeded_engine, conv) is None
    async with sessions() as session:
        row = await session.get(HandoffTicket, ticket)
    assert row is not None
    assert (row.status, row.closed_by, row.closed_at) == ("closed", STAFF, WORLD_NOW)


async def test_another_open_ticket_still_holds_the_transcript(
    seeded_engine: AsyncEngine,
) -> None:
    conv = await _turn_at(seeded_engine, "two-tickets", OLD)
    first = await _ticket(seeded_engine, conv, n=1)
    await _ticket(seeded_engine, conv, n=2)
    sessions = create_session_factory(seeded_engine)

    await close_ticket(sessions, first, STAFF, WORLD_NOW)
    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)

    assert done.held_for_ticket == 1
    assert await _text_of(seeded_engine, conv) is not None


async def test_closing_an_unknown_or_closed_ticket_changes_nothing(
    seeded_engine: AsyncEngine,
) -> None:
    conv = await _turn_at(seeded_engine, "closed-twice", OLD)
    ticket = await _ticket(seeded_engine, conv)
    sessions = create_session_factory(seeded_engine)

    assert await close_ticket(sessions, "TK-NOSUCH", STAFF, WORLD_NOW) == "unknown"
    assert await close_ticket(sessions, ticket, STAFF, WORLD_NOW) == "done"
    later = WORLD_NOW + HOUR
    assert await close_ticket(sessions, ticket, "staff-02", later) == "already_closed"
    async with sessions() as session:
        row = await session.get(HandoffTicket, ticket)
    assert row is not None
    assert (row.closed_by, row.closed_at) == (STAFF, WORLD_NOW)  # the first close


async def _draft(
    engine: AsyncEngine, conv: str, draft_id: str, status: str, at: Any
) -> None:
    async with create_session_factory(engine).begin() as session:
        session.add(
            DraftOrder(
                draft_id=draft_id,
                conversation_id=conv,
                idempotency_key=f"key-{draft_id}",
                payload={
                    "customer": {"name": "Lan", "phone": "0912345678"},
                    "note": "giao giờ hành chính",
                    "result": {"total": 459000},
                },
                status=status,
                created_at=at,
            )
        )


async def test_an_unconverted_draft_loses_its_contact_and_keeps_its_lines(
    seeded_engine: AsyncEngine,
) -> None:
    conv = await _turn_at(seeded_engine, "draft", RECENT)
    await _draft(seeded_engine, conv, "DR-OLD", "pending_staff_confirm", OLD)
    await _draft(seeded_engine, conv, "DR-NEW", "pending_staff_confirm", RECENT)
    await _draft(seeded_engine, conv, "DR-DONE", "converted", OLD)
    sessions = create_session_factory(seeded_engine)

    dry = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=False)
    done = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=True, by=STAFF)
    again = await purge_transcripts(sessions, WORLD_NOW, WINDOWS, apply=False)

    assert (dry.drafts, done.drafts, again.drafts) == (
        Purged(1, False),
        Purged(1, True),
        Purged(0, False),
    )
    async with sessions() as session:
        payloads = {
            d.draft_id: d.payload for d in await session.scalars(select(DraftOrder))
        }
    old = payloads["DR-OLD"]
    assert (old["customer"], old["note"], old["result"]) == (
        None,
        None,
        {"total": 459000},
    )
    assert old["contact_purged_at"] == WORLD_NOW.isoformat()
    assert payloads["DR-NEW"]["customer"] is not None  # inside the draft window
    assert payloads["DR-DONE"]["customer"] is not None  # a converted order stays
