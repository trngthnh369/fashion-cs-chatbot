"""The cost-cap ledger: reserve, settle, consume a turn (Phase 5 slice 3).

Three calls are the whole interface, so the store can be swapped (the plan named
Redis; Postgres is used for one transactional store, see phase-05). No
transaction is ever held across a model call: ``reserve`` commits before the
call, ``settle`` runs after it.

A scope's row is ``budget_windows(scope, window_start)``; windows are fixed and
aligned to the epoch, so every worker computes the same one. Rows are always
locked in the order the caller passes them (conversation, page, global), so two
reservations can never deadlock.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sqlalchemy import func, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from fashioncs.db.models import BudgetTurn, BudgetWindow

EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class Scope:
    """One budget: a USD cap and, for shared scopes, a cap on model turns."""

    key: str  # conversation:<id>, page:<id> or global
    usd_cap: Decimal
    window: timedelta
    turn_cap: int | None = None


@dataclass(frozen=True, slots=True)
class Hold:
    """A reservation: ``amount`` on each (scope, window start) in ``rows``."""

    amount: Decimal
    rows: tuple[tuple[str, datetime], ...]


class BudgetRefused(Exception):
    """A scope cannot take the amount (or the turn); nothing was reserved."""

    def __init__(self, scope: str) -> None:
        super().__init__(scope)
        self.scope = scope


def window_start(now: datetime, window: timedelta) -> datetime:
    """The fixed window holding ``now``: the same on every worker."""
    windows = (now - EPOCH) // window
    return EPOCH + windows * window


async def _row(session: AsyncSession, key: str, start: datetime) -> None:
    await session.execute(
        insert(BudgetWindow)
        .values(scope=key, window_start=start)
        .on_conflict_do_nothing(index_elements=["scope", "window_start"])
    )


async def reserve(
    sessions: async_sessionmaker[AsyncSession],
    scopes: tuple[Scope, ...],
    amount: Decimal,
    now: datetime,
) -> Hold:
    """Reserve ``amount`` on every scope or on none (``BudgetRefused``)."""
    rows: list[tuple[str, datetime]] = []
    async with sessions.begin() as session:
        for scope in scopes:
            start = window_start(now, scope.window)
            await _row(session, scope.key, start)
            w = BudgetWindow
            taken = await session.execute(
                update(w)
                .where(
                    w.scope == scope.key,
                    w.window_start == start,
                    w.spent_usd + w.reserved_usd + amount <= scope.usd_cap,
                )
                .values(reserved_usd=w.reserved_usd + amount)
                .returning(w.scope)
            )
            if taken.scalar_one_or_none() is None:
                raise BudgetRefused(scope.key)  # the transaction rolls back
            rows.append((scope.key, start))
    return Hold(amount, tuple(rows))


async def settle(
    sessions: async_sessionmaker[AsyncSession], hold: Hold, actual: Decimal
) -> None:
    """Replace the reservation by what the call actually cost."""
    async with sessions.begin() as session:
        for key, start in hold.rows:
            w = BudgetWindow
            await session.execute(
                update(w)
                .where(w.scope == key, w.window_start == start)
                .values(
                    reserved_usd=func.greatest(w.reserved_usd - hold.amount, ZERO),
                    spent_usd=w.spent_usd + actual,
                )
            )


async def consume_turn(
    sessions: async_sessionmaker[AsyncSession],
    conversation_id: str,
    inbound_seq: int,
    scopes: tuple[Scope, ...],
    now: datetime,
) -> None:
    """Count one model turn on every scope with a turn cap, once per message.

    A redelivery of a message whose turn was counted counts nothing. Refused
    (``BudgetRefused``): nothing is counted, not even the message's row.
    """
    async with sessions.begin() as session:
        new = await session.execute(
            insert(BudgetTurn)
            .values(conversation_id=conversation_id, inbound_seq=inbound_seq, at=now)
            .on_conflict_do_nothing(index_elements=["conversation_id", "inbound_seq"])
            .returning(BudgetTurn.inbound_seq)
        )
        if new.scalar_one_or_none() is None:
            return
        for scope in scopes:
            if scope.turn_cap is None:
                continue
            start = window_start(now, scope.window)
            await _row(session, scope.key, start)
            w = BudgetWindow
            taken = await session.execute(
                update(w)
                .where(
                    w.scope == scope.key,
                    w.window_start == start,
                    w.turns + 1 <= scope.turn_cap,
                )
                .values(turns=w.turns + 1)
                .returning(w.scope)
            )
            if taken.scalar_one_or_none() is None:
                raise BudgetRefused(scope.key)
