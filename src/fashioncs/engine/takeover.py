"""Staff takeover: take a conversation, release it, and the check before a send.

The flag is ``conversations.takeover``, the one source of truth: the handoff tool
sets it with its ticket, staff set it here. While it is set the runner runs no
flow and calls no model, and a reply prepared before staff took over is
withheld (``TurnRunner._save``). Only an explicit release clears it; there is no
timeout (coordinator decision 2026-11-22). Release also drops any pending
question through the state's compare-and-set, so a customer's "ok" after the
release cannot confirm a draft that was quoted before staff stepped in.

The Phase 6 adapter calls ``may_send`` right before the platform send; it also
reads the kill switch (``bot_switches``), which staff flip with ``set_bot``.
"Off" means silent: from the next message on no flow and no model call runs and
no reply is recorded. A write a running turn already confirmed may still
complete (its reply is withheld); a saved intent resumes once the bot is on.
Messages that arrive while it is off are handled with nothing said: staff read
them in the page inbox.
A staff reply in the inbox is recorded with ``staff_replied`` (by hand, the CLI)
or ``staff_echo`` (Phase 6: the page echo of a message that is not in the bot's
outbox and came from another app): it answers the customer for the
stale-takeover sweep and takes the chat if the bot still had it
(exception-matrix row 20).

Staff close a ticket with ``close_ticket`` once they no longer need it: that
ends the transcript hold (the retention job keeps an open ticket's transcript
up to its maximum). Closing never releases the takeover: release stays explicit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.conversations import insert_staff_reply, locked_conversation
from fashioncs.db.guards import GLOBAL_SCOPE, bot_disabled, page_scope, set_switch
from fashioncs.db.models import Conversation, HandoffTicket
from fashioncs.db.operations import conversation_for_update, staff_takeover
from fashioncs.engine.state import decode, encode

log = structlog.get_logger(__name__)

StaffResult = Literal["done", "unknown", "not_taken"]
Closed = Literal["done", "unknown", "already_closed"]
TICKET_CLOSED = "closed"
TICKET_ID = re.compile(r"TK-[A-Z0-9]{1,32}")
MAX_STAFF_ID = 64
# Plain ids only: no spaces, newlines or escape sequences in the audit columns.
STAFF_ID = re.compile(rf"[A-Za-z0-9._@-]{{1,{MAX_STAFF_ID}}}")
PAGE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


@dataclass(frozen=True, slots=True)
class Released:
    status: StaffResult
    dropped_ask: str | None = None  # the pending question release cleared, if any
    # A confirmed write whose result is still unknown: kept, it resumes on the
    # customer's next message (idempotent; a stale one aborts and reconfirms).
    kept_commit: str | None = None


def staff_id(by: str) -> str:
    """The staff id kept with a change: letters, digits and ``._@-``, 1 to 64."""
    staff = by.strip()
    if STAFF_ID.fullmatch(staff) is None:
        raise ValueError(
            f"a staff id of 1 to {MAX_STAFF_ID} letters, digits or ._@- is needed"
        )
    return staff


async def take(
    sessions: async_sessionmaker[AsyncSession],
    conversation_id: str,
    by: str,
    now: datetime,
) -> StaffResult:
    """Staff take the conversation; the bot is silent from the next check on."""
    staff = staff_id(by)
    async with sessions.begin() as session:
        found = await staff_takeover(session, conversation_id, staff, now)
    if found:
        log.info("takeover_taken", conversation_id=conversation_id, by=staff)
    return "done" if found else "unknown"


async def release(
    sessions: async_sessionmaker[AsyncSession],
    conversation_id: str,
    by: str,
    now: datetime,
) -> Released:
    """Hand the conversation back to the bot; any pending question is dropped.

    The state version moves on, so a turn that loaded the state while staff held
    the chat cannot save over the release (it retries and sees it).
    """
    staff = staff_id(by)
    async with sessions.begin() as session:
        row = await conversation_for_update(session, conversation_id)
        if row is None:
            return Released("unknown")
        if not row.takeover:
            return Released("not_taken")
        state = decode(row.state)
        dropped = state.pending_ask
        kept = state.commit.kind if state.commit is not None else None
        cleared = state.model_copy(update={"pending_flows": (), "pending_ask": None})
        row.state = encode(cleared)
        row.state_version = row.state_version + 1
        row.takeover = False
        row.released_at = now
        row.released_by = staff
        row.updated_at = now
    log.info("takeover_released", conversation_id=conversation_id, by=staff)
    return Released("done", dropped, kept)


async def staff_replied(
    sessions: async_sessionmaker[AsyncSession],
    conversation_id: str,
    by: str,
    now: datetime,
) -> StaffResult:
    """Staff answered in the inbox: record it, and take the chat if not taken."""
    staff = staff_id(by)
    async with sessions.begin() as session:
        row = await conversation_for_update(session, conversation_id)
        if row is None:
            return "unknown"
        await insert_staff_reply(session, conversation_id, now)
        await staff_takeover(session, conversation_id, staff, now)
    log.info("staff_replied", conversation_id=conversation_id, by=staff)
    return "done"


EchoResult = Literal["taken", "recorded", "repeat", "stale"]


def _stale(row: Conversation, sent_at: datetime | None) -> bool:
    """An echo sent before the latest release or the takeover now in force.

    A late or replayed delivery of an old staff reply must neither undo a
    release nor answer customer messages that came after it. An echo whose
    time is unknown counts as old wherever there is a release or a takeover
    to be older than.
    """
    marks = [row.released_at]
    if row.takeover:
        marks.append(row.takeover_at)
    known = [m for m in marks if m is not None]
    if not known:
        return False
    return sent_at is None or sent_at <= max(known)


async def staff_echo(
    sessions: async_sessionmaker[AsyncSession],
    conversation_id: str,
    sender: tuple[str, str, str],
    message_id: str,
    by: str,
    sent_at: datetime | None,
    now: datetime,
) -> EchoResult:
    """A staff reply seen as a page echo: record it and take the chat.

    ``sender`` is the chat's (channel, page, customer): a chat staff open
    before the customer wrote is created taken, so the customer's first
    message finds staff already there. An old echo (``_stale``) changes
    nothing: release stays explicit. The reply is recorded once per echo
    message id; a chat someone already holds keeps its holder (``recorded``),
    a handoff nobody held yet gains one.
    """
    staff = staff_id(by)
    async with sessions.begin() as session:
        row = await locked_conversation(session, conversation_id, sender, now)
        held = row.takeover and row.takeover_by is not None
        if _stale(row, sent_at):
            result: EchoResult = "stale"
        else:
            reply = await insert_staff_reply(
                session, conversation_id, now, inbound_id=message_id
            )
            # A repeat took the chat the first time, in the same transaction;
            # taking it again could undo a release made since.
            if reply.new and not held:
                await staff_takeover(session, conversation_id, staff, now)
            result = "repeat" if not reply.new else "recorded" if held else "taken"
    log.info("staff_echo", conversation_id=conversation_id, by=staff, status=result)
    return result


def switch_scope(page_id: str | None) -> str:
    """``global``, or ``page:<id>`` for a page id of plain characters."""
    if page_id is None:
        return GLOBAL_SCOPE
    if PAGE_ID.fullmatch(page_id) is None:
        raise ValueError("a page id of 1 to 64 letters, digits or ._-")
    return page_scope(page_id)


async def set_bot(
    sessions: async_sessionmaker[AsyncSession],
    scope: str,
    disabled: bool,
    by: str,
    now: datetime,
) -> None:
    """Flip the kill switch; every worker reads it on the next turn and send."""
    staff = staff_id(by)
    async with sessions.begin() as session:
        await set_switch(session, scope, disabled, staff, now)
    log.warning("kill_switch", scope=scope, disabled=disabled, by=staff)


async def may_send(session: AsyncSession, conversation_id: str) -> bool:
    """Whether the bot may still send here: no takeover and no kill switch now.

    A read, not a lock: between this check and the platform send staff can still
    take the chat. The Phase 6 adapter should hold the row (``FOR SHARE``) across
    the send, or accept that one message may cross a takeover. The 24-hour
    window is the adapter's own check (``guards.pre.window_open``).
    """
    row = await session.get(Conversation, conversation_id, populate_existing=True)
    if row is None or row.takeover:
        return False
    return not await bot_disabled(session, row.page_id)


async def close_ticket(
    sessions: async_sessionmaker[AsyncSession],
    ticket_id: str,
    by: str,
    now: datetime,
) -> Closed:
    """Staff close a handoff ticket: its conversation's transcript hold ends."""
    staff = staff_id(by)
    async with sessions.begin() as session:
        row = await session.get(HandoffTicket, ticket_id, with_for_update=True)
        if row is None:
            return "unknown"
        if row.status == TICKET_CLOSED:
            return "already_closed"
        row.status = TICKET_CLOSED
        row.closed_at = now
        row.closed_by = staff
    log.info("ticket_closed", ticket_id=ticket_id, by=staff)
    return "done"
