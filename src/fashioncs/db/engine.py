"""Async SQLAlchemy engine and session factory (asyncpg driver)."""

from __future__ import annotations

import asyncio

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from fashioncs.config import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """Create the process engine; ``pool_pre_ping`` survives Postgres restarts.

    ``hide_parameters``: a statement error never carries the bound values (a
    customer's text, phone or address) into its message, a log or a traceback.
    """
    return create_async_engine(
        settings.database_url(), pool_pre_ping=True, hide_parameters=True
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Sessions do not expire objects on commit, so values stay readable after it."""
    return async_sessionmaker(engine, expire_on_commit=False)


async def warm_up(engine: AsyncEngine, connections: int = 2) -> None:
    """Open pool connections before the first turn.

    A cold asyncpg connection (connect plus codec setup) measured 0.6-1.0 s on the
    Windows + Docker dev stack, longer than a read tool's 0.5 s budget; a timed-out
    attempt also discards its connection, so the retry would start cold again.
    """

    async def touch() -> None:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async with asyncio.TaskGroup() as group:
        for _ in range(connections):
            group.create_task(touch())
