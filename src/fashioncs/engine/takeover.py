"""Staff takeover: take a conversation, release it, and the check before a send.

The flag is ``conversations.takeover``, the one source of truth: the handoff tool
sets it with its ticket, staff set it here. While it is set the runner runs no
flow and calls no model, and a reply prepared before staff took over is
withheld (``TurnRunner._save``). Only an explicit release clears it; there is no
timeout (coordinator decision 2026-11-22). Release also drops any pending
question through the state's compare-and-set, so a customer's "ok" after the
release cannot confirm a draft that was quoted before staff stepped in.

The Phase 6 adapter calls ``may_send`` right before the platform send.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.models import Conversation
from fashioncs.db.operations import conversation_for_update, staff_takeover
from fashioncs.engine.state import decode, encode

log = structlog.get_logger(__name__)

StaffResult = Literal["done", "unknown", "not_taken"]
MAX_STAFF_ID = 64
# Plain ids only: no spaces, newlines or escape sequences in the audit columns.
STAFF_ID = re.compile(rf"[A-Za-z0-9._@-]{{1,{MAX_STAFF_ID}}}")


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
        log.info("takeover_taken", conversation_id=conversation_id)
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
    log.info("takeover_released", conversation_id=conversation_id)
    return Released("done", dropped, kept)


async def may_send(session: AsyncSession, conversation_id: str) -> bool:
    """Whether the bot may still send to this conversation (no takeover now).

    A read, not a lock: between this check and the platform send staff can still
    take the chat. The Phase 6 adapter should hold the row (``FOR SHARE``) across
    the send, or accept that one message may cross a takeover.
    """
    row = await session.get(Conversation, conversation_id, populate_existing=True)
    return row is not None and not row.takeover
