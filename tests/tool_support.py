"""Helpers shared by the tool integration tests (importable: tests/ is on the path)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.db.models import Conversation, Turn
from fashioncs.db.operations import INBOUND_ROLE
from fashioncs.tools.base import ToolContext

# The synthetic world's evening of AS_OF, after the seeded history ends (18:00).
WORLD_NOW = datetime(2026, 11, 20, 13, 0, tzinfo=UTC)
FIXTURE_PSID = "3685338503422582"  # C00007, owner of the LS-9000x fixture orders


class ContextFactory(Protocol):
    def __call__(
        self,
        *,
        psid: str = ...,
        now: datetime = ...,
        conversation_id: str = ...,
        inbound_hwm: int = ...,
        timeout_s: float = ...,
        page_id: str = ...,
        page_budget: int | None = ...,
    ) -> ToolContext: ...


async def add_conversation(
    engine: AsyncEngine,
    ctx: ToolContext,
    *,
    customer_turns: int = 0,
    draft_version: int = 0,
) -> None:
    """The conversation row (and customer turns) the engine would have written."""
    now = ctx.now()
    async with engine.begin() as conn:
        await conn.execute(
            insert(Conversation).values(
                conversation_id=ctx.conversation_id,
                channel=ctx.caller.channel,
                page_id=ctx.caller.page_id,
                channel_user_id=ctx.caller.channel_user_id,
                customer_id=None,
                state={},
                draft_version=draft_version,
                created_at=now,
                updated_at=now,
            )
        )
        for seq in range(1, customer_turns + 1):
            await conn.execute(
                insert(Turn).values(
                    turn_id=f"{ctx.conversation_id}-t{seq}",
                    conversation_id=ctx.conversation_id,
                    seq=seq,
                    role=INBOUND_ROLE,
                    text="xin chào",
                    created_at=now,
                )
            )
