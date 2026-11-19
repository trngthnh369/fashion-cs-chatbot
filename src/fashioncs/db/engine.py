"""Async SQLAlchemy engine and session factory (asyncpg driver)."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from fashioncs.config import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """Create the process engine; ``pool_pre_ping`` survives Postgres restarts."""
    return create_async_engine(settings.database_url(), pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Sessions do not expire objects on commit, so values stay readable after it."""
    return async_sessionmaker(engine, expire_on_commit=False)
