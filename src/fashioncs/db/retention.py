"""Retention jobs: transcripts and the cost ledger (Phase 5 slice 4).

Each job is a dry run unless ``apply`` is set, and the dry run and the change
share one selection, so what a dry run counts is exactly what ``apply`` touches.
Both report counts only, never a row's content; an applied run logs who ran it.

- **Transcripts:** a turn older than the window has its text scrubbed (null)
  and ``text_purged_at`` set. The row stays: the next seq is the highest one
  plus one, and the duplicate check compares seqs, so deleting rows would let
  an old message id or seq come back. Bot replies are scrubbed too.
  A conversation idle for as long loses the personal data in its state (the
  order draft's name, phone and address, the size slots, the order id). One
  holding a saved write intent keeps it, and is counted: the intent is the
  record of a confirmed request, waiting for its retry (the Phase 6 hold bound
  ends it).
- **Open tickets:** a conversation with an open handoff ticket keeps its text and
  state while staff need them, up to the absolute maximum; past it, they are
  scrubbed anyway and counted.
- **Queue and outbox text:** an inbound or outbound row still holding text
  after the window (a row is normally emptied once done) loses it.
- **Unconverted drafts:** a draft order still waiting for staff after the draft
  window loses its contact and note; its lines and prices stay. A confirmed
  order is a business record and is never touched here.
- **Ledger:** ``budget_windows`` rows whose window started before the cutoff,
  and ``budget_turns`` rows consumed before it, are deleted. Settings refuses a
  retention shorter than the longest budget window, so no running window (and
  no spent cap) is ever reset.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, cast

import structlog
from sqlalchemy import (
    ColumnElement,
    CursorResult,
    and_,
    case,
    delete,
    exists,
    func,
    not_,
    or_,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.config import Settings
from fashioncs.db.models import (
    BudgetTurn,
    BudgetWindow,
    Conversation,
    DraftOrder,
    HandoffTicket,
    InboundMessage,
    OutboundMessage,
    Turn,
)
from fashioncs.engine.state import (
    decode,
    draft_version,
    encode,
    without_personal_data,
)
from fashioncs.tools.draft_order import PENDING
from fashioncs.tools.handoff import OPEN

log = structlog.get_logger(__name__)

Sessions = async_sessionmaker[AsyncSession]
# The state keys ``without_personal_data`` clears (a JSON null when empty).
PERSONAL_STATE_KEYS = (
    "order",
    "ret",
    "pending_ask",
    "order_id",
    "height_cm",
    "weight_kg",
    "usual_size",
    "fit_pref",
)
# The draft payload keys that hold the customer's own words or contact.
DRAFT_CONTACT_KEYS = ("customer", "note")
# Inbound rows still to run: closed when their text is scrubbed.
_QUEUED_OPEN = ("pending", "deferred", "processing")


@dataclass(frozen=True, slots=True)
class Purged:
    """How many rows the job selected, and whether it changed them."""

    rows: int
    applied: bool


@dataclass(frozen=True, slots=True)
class TranscriptWindows:
    """The transcript job's three windows, read once from ``Settings``."""

    transcript: timedelta
    open_ticket_max: timedelta
    draft: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> TranscriptWindows:
        return cls(
            transcript=timedelta(days=settings.retention_transcript_days),
            open_ticket_max=timedelta(days=settings.retention_transcript_max_days),
            draft=timedelta(days=settings.retention_draft_days),
        )


@dataclass(frozen=True, slots=True)
class TranscriptsPurged:
    turns: Purged
    states: Purged
    drafts: Purged
    queued: Purged  # inbound and outbound rows whose text was still kept
    kept_writes: int  # idle conversations whose saved write intent stays
    held_for_ticket: int  # turns kept because their ticket is still open
    forced: int  # turns past the open-ticket maximum, scrubbed anyway


@dataclass(frozen=True, slots=True)
class LedgerPurged:
    windows: Purged
    turns: Purged


def _cutoff(now: datetime, keep: timedelta) -> datetime:
    if now.tzinfo is None:
        raise ValueError("the retention clock must be timezone aware")
    if keep <= timedelta(0):
        raise ValueError("a retention window must be positive")
    return now - keep


def _rows(result: Any) -> int:
    # An UPDATE or DELETE without RETURNING is a cursor result: rowcount is exact.
    return int(cast(CursorResult[Any], result).rowcount)


async def _count(session: AsyncSession, model: Any, where: Any) -> int:
    value = await session.scalar(select(func.count()).select_from(model).where(*where))
    return int(value or 0)


def _open_ticket(conversation_id: Any) -> ColumnElement[bool]:
    return exists().where(
        HandoffTicket.conversation_id == conversation_id,
        HandoffTicket.status == OPEN,
    )


def _due(
    created: Any, conversation_id: Any, cutoff: datetime, maximum: datetime
) -> ColumnElement[bool]:
    """Past the window, and either no open ticket or past the absolute maximum."""
    return and_(
        created < cutoff,
        or_(not_(_open_ticket(conversation_id)), created < maximum),
    )


def _forced(created: Any, conversation_id: Any, maximum: datetime) -> Any:
    return and_(created < maximum, _open_ticket(conversation_id))


def _held(
    created: Any, conversation_id: Any, cutoff: datetime, maximum: datetime
) -> Any:
    return and_(created < cutoff, created >= maximum, _open_ticket(conversation_id))


def _personal(column: Any) -> ColumnElement[bool]:
    return or_(*(column[k].astext.is_not(None) for k in PERSONAL_STATE_KEYS))


def _without_intent() -> ColumnElement[bool]:
    no_intent = Conversation.state["commit"].astext.is_(None)
    return cast(ColumnElement[bool], no_intent)


async def _scrub_states(session: AsyncSession, where: Any) -> int:
    rows = await session.scalars(select(Conversation).where(*where).with_for_update())
    scrubbed = 0
    for row in rows:
        scrubbed_state = without_personal_data(decode(row.state))
        row.state = encode(scrubbed_state)
        row.draft_version = draft_version(scrubbed_state)  # as save_state keeps it
        # A turn that loaded the old state cannot save over the scrub.
        row.state_version = row.state_version + 1
        scrubbed += 1
    return scrubbed


async def _scrub_drafts(session: AsyncSession, where: Any, now: datetime) -> int:
    rows = await session.scalars(select(DraftOrder).where(*where).with_for_update())
    scrubbed = 0
    for row in rows:
        payload = dict(row.payload)
        for key in DRAFT_CONTACT_KEYS:
            payload[key] = None
        payload["contact_purged_at"] = now.isoformat()
        row.payload = payload
        scrubbed += 1
    return scrubbed


async def _scrub_queued(
    session: AsyncSession, inbound: Any, outbound: Any, now: datetime
) -> int:
    """Old queued text goes. An inbound row still to run is closed with it
    (``failed``, ``scrubbed``): run without its text it would be an empty message.
    """
    gone_in = await session.execute(
        update(InboundMessage)
        .where(*inbound)
        .values(
            text=None,
            status=case(
                (InboundMessage.status.in_(_QUEUED_OPEN), "failed"),
                else_=InboundMessage.status,
            ),
            reason=case(
                (InboundMessage.status.in_(_QUEUED_OPEN), "scrubbed"),
                else_=InboundMessage.reason,
            ),
            done_at=case(
                (InboundMessage.status.in_(_QUEUED_OPEN), now),
                else_=InboundMessage.done_at,
            ),
            lease_until=None,
            claim_token=None,
        )
    )
    gone_out = await session.execute(
        update(OutboundMessage).where(*outbound).values(text=None)
    )
    return _rows(gone_in) + _rows(gone_out)


async def purge_transcripts(
    sessions: Sessions,
    now: datetime,
    windows: TranscriptWindows,
    apply: bool,
    by: str | None = None,
) -> TranscriptsPurged:
    """Scrub old turn text, idle state and draft contacts (dry run unless ``apply``)."""
    cutoff = _cutoff(now, windows.transcript)
    maximum = _cutoff(now, windows.open_ticket_max)
    draft_cutoff = _cutoff(now, windows.draft)
    if apply and not by:
        raise ValueError("an applied retention run names who ran it")
    unpurged = Turn.text_purged_at.is_(None)
    turns = (unpurged, _due(Turn.created_at, Turn.conversation_id, cutoff, maximum))
    idle = (
        _personal(Conversation.state),
        _due(Conversation.updated_at, Conversation.conversation_id, cutoff, maximum),
    )
    states = (*idle, _without_intent())
    with_intent = (*idle, not_(_without_intent()))
    drafts = (
        DraftOrder.status == PENDING,
        DraftOrder.created_at < draft_cutoff,
        DraftOrder.payload["contact_purged_at"].astext.is_(None),
    )
    inbound = (
        InboundMessage.text.is_not(None),
        InboundMessage.received_at < cutoff,
        # A row a worker holds right now is left to it (its turn holds the text).
        not_(
            and_(
                InboundMessage.status == "processing",
                InboundMessage.lease_until > now,
            )
        ),
    )
    outbound = (OutboundMessage.text.is_not(None), OutboundMessage.created_at < cutoff)
    async with sessions.begin() as session:
        kept = await _count(session, Conversation, with_intent)
        forced = await _count(
            session,
            Turn,
            (unpurged, _forced(Turn.created_at, Turn.conversation_id, maximum)),
        )
        held = await _count(
            session,
            Turn,
            (unpurged, _held(Turn.created_at, Turn.conversation_id, cutoff, maximum)),
        )
        if not apply:
            return TranscriptsPurged(
                Purged(await _count(session, Turn, turns), False),
                Purged(await _count(session, Conversation, states), False),
                Purged(await _count(session, DraftOrder, drafts), False),
                Purged(
                    await _count(session, InboundMessage, inbound)
                    + await _count(session, OutboundMessage, outbound),
                    False,
                ),
                kept,
                held,
                forced,
            )
        result = await session.execute(
            update(Turn).where(*turns).values(text=None, text_purged_at=now)
        )
        done = TranscriptsPurged(
            Purged(_rows(result), True),
            Purged(await _scrub_states(session, states), True),
            Purged(await _scrub_drafts(session, drafts, now), True),
            Purged(await _scrub_queued(session, inbound, outbound, now), True),
            kept,
            held,
            forced,
        )
    log.info(
        "retention_applied",
        kind="transcripts",
        by=by,
        rows=done.turns.rows,
        states=done.states.rows,
        drafts=done.drafts.rows,
        queued=done.queued.rows,
        kept=kept,
        held=held,
        forced=forced,
    )
    return done


async def purge_ledger(
    sessions: Sessions,
    now: datetime,
    keep: timedelta,
    apply: bool,
    by: str | None = None,
) -> LedgerPurged:
    """Delete ledger rows older than ``keep`` (a dry run unless ``apply``)."""
    cutoff = _cutoff(now, keep)
    if apply and not by:
        raise ValueError("an applied retention run names who ran it")
    windows = (BudgetWindow.window_start < cutoff,)
    turns = (BudgetTurn.at < cutoff,)
    async with sessions.begin() as session:
        if not apply:
            return LedgerPurged(
                Purged(await _count(session, BudgetWindow, windows), False),
                Purged(await _count(session, BudgetTurn, turns), False),
            )
        gone_windows = await session.execute(delete(BudgetWindow).where(*windows))
        gone_turns = await session.execute(delete(BudgetTurn).where(*turns))
        done = LedgerPurged(
            Purged(_rows(gone_windows), True), Purged(_rows(gone_turns), True)
        )
    log.info(
        "retention_applied",
        kind="ledger",
        by=by,
        rows=done.windows.rows,
        checked=done.turns.rows,
    )
    return done
