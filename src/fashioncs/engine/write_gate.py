"""The one point every write tool passes: the kill switch and the breaker.

``GatedWrites`` wraps the write gateway where the runner builds it, so the
resume of a saved intent, the commit of a new one, an escalation and the window
handoff all pass through it. Right before ``create_draft_order`` or
``create_return_request`` runs it reads the kill switch (this page and global)
and the LLM breaker; either one holds the write (``WriteHeld``): the intent stays
saved with its attempts unchanged, and the message waits for the job's retry.

``handoff_to_staff`` is never held: it sends the customer nothing, and it is how
staff learn, during an outage or with the bot switched off.

A failed kill-switch read raises: nothing is written when the switch cannot be
read (fail closed).

Every write tool, the handoff included, first checks the job's fence (Phase 6
slice 2): a job that lost its hold on the chat writes nothing (``LostLock``).
The tools run in their own transactions, so this is a check right before the
call; their idempotency keys cover the rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.guards import bot_disabled
from fashioncs.engine.gateway import WriteGateway
from fashioncs.tools.base import ToolResult
from fashioncs.tools.draft_order import DraftOrderInput, DraftResult
from fashioncs.tools.handoff import HandoffInput, HandoffResult
from fashioncs.tools.returns import ReturnRequestInput, ReturnRequestResult

log = structlog.get_logger(__name__)

HeldBy = Literal["kill_switch", "breaker"]


class Fence(Protocol):
    """The job's hold (``run_types.TurnFence``), seen from the write gate."""

    async def check(self, session: AsyncSession, supersede: bool) -> None: ...


@runtime_checkable
class Breaker(Protocol):
    """A circuit breaker the engine can read (``llm.fallback.FallbackLLM``)."""

    def is_open(self) -> bool: ...


class WriteHeld(Exception):
    """The write did not run: the kill switch is on or the breaker is open."""

    def __init__(self, by: HeldBy) -> None:
        super().__init__(by)
        self.by: HeldBy = by


@dataclass(frozen=True, slots=True)
class GatedWrites:
    inner: WriteGateway
    sessions: async_sessionmaker[AsyncSession]
    page_id: str
    breaker: Breaker | None
    fence: Fence | None = None

    async def _fenced(self) -> None:
        if self.fence is not None:
            async with self.sessions() as session:
                await self.fence.check(session, False)

    async def _gate(self) -> None:
        await self._fenced()
        if self.breaker is not None and self.breaker.is_open():
            log.warning("write_held", by="breaker")
            raise WriteHeld("breaker")
        async with self.sessions() as session:
            if await bot_disabled(session, self.page_id):
                log.warning("write_held", by="kill_switch")
                raise WriteHeld("kill_switch")

    async def create_draft_order(self, inp: DraftOrderInput) -> ToolResult[DraftResult]:
        await self._gate()
        return await self.inner.create_draft_order(inp)

    async def create_return_request(
        self, inp: ReturnRequestInput
    ) -> ToolResult[ReturnRequestResult]:
        await self._gate()
        return await self.inner.create_return_request(inp)

    async def handoff_to_staff(self, inp: HandoffInput) -> ToolResult[HandoffResult]:
        await self._fenced()  # never held, but never by a job that lost the chat
        return await self.inner.handoff_to_staff(inp)
