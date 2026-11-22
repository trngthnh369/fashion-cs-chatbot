"""The engine's own rows: the conversation, its turns and its saved state.

Writer contract (``db/operations.py``): a customer turn is inserted while holding
the conversation row lock, so a write tool's commit-point check (which takes the
same lock) never races an arriving message.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.db.models import Conversation, Turn
from fashioncs.db.operations import (
    INBOUND_ROLE,
    STAFF_ROLE,
    conversation_for_update,
)

REPLY_ROLE = "bot"
CONVERSATION_PREFIX = "cv-"
CONVERSATION_ID_CHARS = 24


def conversation_id_for(channel: str, page_id: str, channel_user_id: str) -> str:
    """One conversation per sender and page; the id never carries the raw user id."""
    raw = "\x1f".join((channel, page_id, channel_user_id))
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return CONVERSATION_PREFIX + digest[:CONVERSATION_ID_CHARS]


async def locked_conversation(
    session: AsyncSession,
    conversation_id: str,
    sender: tuple[str, str, str],
    now: datetime,
) -> Conversation:
    """The conversation row, created if new, locked until the transaction ends."""
    channel, page_id, user_id = sender
    await session.execute(
        insert(Conversation)
        .values(
            conversation_id=conversation_id,
            channel=channel,
            page_id=page_id,
            channel_user_id=user_id,
            customer_id=None,
            state={},
            created_at=now,
            updated_at=now,
        )
        # Either unique key: the id and the sender name the same conversation,
        # and two first loads racing must not fail on the second key.
        .on_conflict_do_nothing()
    )
    conversation = await conversation_for_update(session, conversation_id)
    if conversation is None:  # pragma: no cover - inserted above in this transaction
        raise RuntimeError("conversation row vanished under its lock")
    if (conversation.channel, conversation.page_id, conversation.channel_user_id) != (
        channel,
        page_id,
        user_id,
    ):
        raise PermissionError("conversation id belongs to another sender")
    return conversation


async def _next_seq(session: AsyncSession, conversation_id: str) -> int:
    value = await session.scalar(
        select(func.coalesce(func.max(Turn.seq), 0)).where(
            Turn.conversation_id == conversation_id
        )
    )
    return int(value or 0) + 1


@dataclass(frozen=True, slots=True)
class Inserted:
    seq: int
    new: bool  # False: a redelivery of a message already stored


async def insert_inbound(
    session: AsyncSession,
    conversation_id: str,
    inbound_id: str,
    text: str,
    now: datetime,
    original_length: int | None = None,
) -> Inserted:
    """Store the customer message once per inbound id (caller holds the row lock).

    ``original_length``: the length before the ingress cut, when one was made.
    """
    existing = await session.scalar(
        select(Turn.seq).where(
            Turn.conversation_id == conversation_id, Turn.inbound_id == inbound_id
        )
    )
    if existing is not None:
        return Inserted(seq=int(existing), new=False)
    seq = await _next_seq(session, conversation_id)
    session.add(
        Turn(
            turn_id=f"{conversation_id}-{seq}",
            conversation_id=conversation_id,
            seq=seq,
            role=INBOUND_ROLE,
            text=text,
            inbound_id=inbound_id,
            original_length=original_length,
            created_at=now,
        )
    )
    await session.flush()
    return Inserted(seq=seq, new=True)


async def insert_reply(
    session: AsyncSession, conversation_id: str, text: str, now: datetime
) -> int:
    """The bot's reply turn; its seq names the outbox row that sends it."""
    seq = await _next_seq(session, conversation_id)
    session.add(
        Turn(
            turn_id=f"{conversation_id}-{seq}",
            conversation_id=conversation_id,
            seq=seq,
            role=REPLY_ROLE,
            text=text,
            created_at=now,
        )
    )
    return seq


async def insert_staff_reply(
    session: AsyncSession,
    conversation_id: str,
    now: datetime,
    inbound_id: str | None = None,
) -> Inserted:
    """A staff reply in the inbox (caller holds the row lock); its text stays there.

    It answers every customer turn before it for the stale-takeover sweep.
    ``inbound_id``: the page echo's message id, so a redelivered echo records
    the reply once (the CLI's manual record has none).
    """
    if inbound_id is not None:
        existing = await session.scalar(
            select(Turn.seq).where(
                Turn.conversation_id == conversation_id, Turn.inbound_id == inbound_id
            )
        )
        if existing is not None:
            return Inserted(seq=int(existing), new=False)
    seq = await _next_seq(session, conversation_id)
    session.add(
        Turn(
            turn_id=f"{conversation_id}-{seq}",
            conversation_id=conversation_id,
            seq=seq,
            role=STAFF_ROLE,
            text="",
            inbound_id=inbound_id,
            created_at=now,
        )
    )
    await session.flush()
    return Inserted(seq=seq, new=True)


async def customer_history(
    session: AsyncSession, conversation_id: str, before_seq: int, limit: int
) -> list[str]:
    """The customer's earlier messages, oldest first (grounding sources only).

    A message the retention job scrubbed is gone: it is not context any more.
    """
    rows = await session.scalars(
        select(Turn.text)
        .where(
            Turn.conversation_id == conversation_id,
            Turn.role == INBOUND_ROLE,
            Turn.seq < before_seq,
            Turn.text.is_not(None),
        )
        .order_by(Turn.seq.desc())
        .limit(limit)
    )
    return [t for t in reversed(list(rows)) if t is not None]


async def customer_burst(
    session: AsyncSession, conversation_id: str, after_seq: int, upto_seq: int
) -> list[tuple[int, str]]:
    """The customer's messages in ``(after_seq, upto_seq]``, oldest first: the
    burst one turn answers (a scrubbed message counts with no text)."""
    rows = await session.execute(
        select(Turn.seq, Turn.text)
        .where(
            Turn.conversation_id == conversation_id,
            Turn.role == INBOUND_ROLE,
            Turn.seq > after_seq,
            Turn.seq <= upto_seq,
        )
        .order_by(Turn.seq)
    )
    return [(seq, text or "") for seq, text in rows]


async def save_state(
    session: AsyncSession,
    conversation_id: str,
    state: dict[str, Any],
    expected_version: int,
    draft_version: int,
    now: datetime,
) -> bool:
    """Compare-and-set: write only if nobody saved since ``expected_version``."""
    result = await session.execute(
        update(Conversation)
        .where(
            Conversation.conversation_id == conversation_id,
            Conversation.state_version == expected_version,
        )
        .values(
            state=state,
            state_version=expected_version + 1,
            draft_version=draft_version,
            updated_at=now,
        )
        .returning(Conversation.state_version)
    )
    return result.scalar_one_or_none() is not None
