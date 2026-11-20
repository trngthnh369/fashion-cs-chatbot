"""Seeding into the compose Postgres: counts, idempotency, protection of bot data.

Runs against the ``fashioncs_test`` database (see ``conftest.py``): the forced loads
here truncate every table, bot data included.
"""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import delete, insert, text
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset
from fashioncs.data.generate import generate
from fashioncs.data.load import SeedRefused, load_dataset, table_counts
from fashioncs.db.engine import create_engine
from fashioncs.db.models import Conversation
from fashioncs.knowledge.sources import load_knowledge

pytestmark = pytest.mark.integration

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


@pytest.fixture(scope="module")
def default_dataset() -> Dataset:
    return generate(load_knowledge(KNOWLEDGE_DIR))


@pytest.fixture
async def engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(settings)
    yield engine
    await engine.dispose()


async def test_seed_loads_every_table_with_the_dataset_counts(
    engine: AsyncEngine, default_dataset: Dataset
) -> None:
    await load_dataset(engine, default_dataset, force=True)

    assert await table_counts(engine) == default_dataset.counts()


async def test_second_seed_of_the_same_dataset_writes_nothing(
    engine: AsyncEngine, default_dataset: Dataset
) -> None:
    await load_dataset(engine, default_dataset, force=True)

    second = await load_dataset(engine, default_dataset)

    assert not second.changed
    assert await table_counts(engine) == default_dataset.counts()


async def test_reseed_refuses_while_bot_data_exists_unless_forced(
    engine: AsyncEngine, default_dataset: Dataset
) -> None:
    await load_dataset(engine, default_dataset, force=True)
    now = datetime(2026, 11, 20, tzinfo=UTC)
    async with engine.begin() as conn:
        await conn.execute(
            insert(Conversation),
            [
                {
                    "conversation_id": "conv-test",
                    "channel": "simulator",
                    "page_id": "page",
                    "channel_user_id": "user",
                    "customer_id": None,
                    "state": {},
                    "created_at": now,
                    "updated_at": now,
                }
            ],
        )
    changed = copy.deepcopy(default_dataset.tables)
    changed["customers"][0]["display_name"] = "Tên Khác Hẳn"
    other = Dataset(
        seed=default_dataset.seed, as_of=default_dataset.as_of, tables=changed
    )

    try:
        with pytest.raises(SeedRefused):
            await load_dataset(engine, other)
        forced = await load_dataset(engine, default_dataset, force=True)
    finally:
        async with engine.begin() as conn:
            await conn.execute(delete(Conversation))

    assert forced.changed
    async with engine.connect() as conn:
        left = await conn.scalar(text("SELECT count(*) FROM conversations"))
    assert left == 0


async def test_loaded_values_round_trip(
    engine: AsyncEngine, default_dataset: Dataset
) -> None:
    await load_dataset(engine, default_dataset, force=True)
    expected = next(
        o for o in default_dataset.tables["orders"] if o["order_id"] == "LS-90001"
    )

    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT placed_at AT TIME ZONE 'Asia/Ho_Chi_Minh', total_vnd, eta"
                    " FROM orders WHERE order_id = 'LS-90001'"
                )
            )
        ).one()

    assert row[0] == datetime(2026, 9, 30, 23, 59)  # local wall time
    assert row[1] == expected["total_vnd"]
    assert row[2].isoformat() == expected["eta"]
