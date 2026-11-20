"""Integration tests need the compose stack: skip locally if it is down, fail in CI.

They run against their own database, ``fashioncs_test``, created and migrated here.
Seeding tests truncate every table, so they must never touch the ``fashioncs``
database a developer runs the bot against.
"""

from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from fashioncs.config import Settings

STACK_PORTS = {"postgres": 55432, "redis": 56379}
TEST_DB = "fashioncs_test"
ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


def _reachable(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session", autouse=True)
def _require_stack() -> None:
    down = [name for name, port in STACK_PORTS.items() if not _reachable(port)]
    if not down:
        return
    message = f"compose stack not reachable ({', '.join(down)}); run `fashioncs up`"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


async def _ensure_database(settings: Settings) -> None:
    admin_url = settings.database_url().set(database="postgres")
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": TEST_DB},
            )
            if not exists:
                # Constant identifier: CREATE DATABASE takes no bind parameters.
                await conn.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def _test_database(_require_stack: None) -> Settings:
    """Create and migrate ``fashioncs_test`` once per session."""
    settings = Settings(_env_file=None, postgres_db=TEST_DB)
    asyncio.run(_ensure_database(settings))
    config = Config(str(ALEMBIC_INI))
    config.attributes["settings"] = settings
    command.upgrade(config, "head")
    return settings


@pytest.fixture
def settings(_test_database: Settings) -> Settings:
    """Overrides the root fixture: integration tests only see the test database."""
    if not _test_database.postgres_db.endswith("_test"):
        pytest.fail(f"refusing to run against {_test_database.postgres_db!r}")
    return _test_database
