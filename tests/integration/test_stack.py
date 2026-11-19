"""Integration checks against the compose stack (`uv run fashioncs up` + `migrate`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import redis.asyncio as redis
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text

from fashioncs.config import Settings
from fashioncs.db.engine import create_engine

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


async def test_migration_installed_vector_and_trgm(settings: Settings) -> None:
    engine = create_engine(settings)
    try:
        async with engine.connect() as conn:
            rows = await conn.execute(
                text(
                    "SELECT extname FROM pg_extension"
                    " WHERE extname IN ('vector', 'pg_trgm')"
                )
            )
            installed = {row[0] for row in rows}
            version = await conn.scalar(text("SELECT version_num FROM alembic_version"))
    finally:
        await engine.dispose()

    assert installed == {"vector", "pg_trgm"}
    assert (
        version == ScriptDirectory.from_config(Config(ALEMBIC_INI)).get_current_head()
    )


async def test_vector_and_trigram_operators_work(settings: Settings) -> None:
    engine = create_engine(settings)
    try:
        async with engine.connect() as conn:
            distance = await conn.scalar(
                text("SELECT '[1,0]'::vector <-> '[0,0]'::vector")
            )
            similarity = await conn.scalar(
                text("SELECT similarity('ao thun', 'ao thun nam')")
            )
    finally:
        await engine.dispose()

    assert distance == pytest.approx(1.0)
    assert similarity > 0.5


async def test_redis_responds(settings: Settings) -> None:
    client = redis.from_url(settings.redis_url.get_secret_value())
    try:
        assert await client.ping()
    finally:
        await client.aclose()
