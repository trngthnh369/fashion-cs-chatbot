"""Load a validated dataset into Postgres, idempotently.

- Same dataset hash already loaded: nothing is written.
- Different dataset: the seeded tables are replaced in one transaction.
- Operational rows (conversations, drafts, return requests, tickets) reference the
  seeded tables; replacing them would orphan or wipe bot data, so the load refuses
  unless ``force`` is set, in which case operational tables are cleared too.
  ``force`` also reloads when the hash already matches.

The checks run under ``ACCESS EXCLUSIVE`` locks on every table the load touches, so
neither a bot write nor a second ``seed`` can slip in between the checks and the
``TRUNCATE``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from sqlalchemy import Date, DateTime, Table, func, insert, select, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from fashioncs.data.dataset import TABLE_ORDER, Dataset, Row, parse_utc
from fashioncs.db.models import OPERATIONAL_TABLES, SEEDED_TABLES, Base, SeedMeta

HASH_KEY = "dataset_hash"
# Every table a load may rewrite. TRUNCATE lists them all explicitly and never uses
# CASCADE: a table added later must be added here on purpose (a unit test checks the
# set equals the metadata), not wiped as a side effect.
LOADED_TABLES: tuple[str, ...] = (*OPERATIONAL_TABLES, *SEEDED_TABLES, "seed_meta")


class SeedRefused(RuntimeError):
    """Loading would destroy operational data and ``force`` was not given."""


@dataclass(frozen=True, slots=True)
class LoadResult:
    changed: bool
    dataset_hash: str
    counts: dict[str, int]


def _convert(table: Table, row: Row) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for column in table.columns:
        value = row[column.name]
        if value is not None and isinstance(column.type, DateTime):
            value = parse_utc(value)
        elif value is not None and isinstance(column.type, Date):
            value = date.fromisoformat(value)
        converted[column.name] = value
    return converted


def _table_list(conn: AsyncConnection) -> str:
    preparer = conn.dialect.identifier_preparer
    return ", ".join(
        preparer.format_table(Base.metadata.tables[name]) for name in LOADED_TABLES
    )


async def _loaded_hash(conn: AsyncConnection) -> str | None:
    result = await conn.execute(select(SeedMeta.value).where(SeedMeta.key == HASH_KEY))
    return result.scalar_one_or_none()


async def _operational_rows(conn: AsyncConnection) -> int:
    total = 0
    for name in OPERATIONAL_TABLES:
        table = Base.metadata.tables[name]
        total += (
            await conn.execute(select(func.count()).select_from(table))
        ).scalar_one()
    return total


async def operational_row_count(engine: AsyncEngine) -> int:
    """Rows of bot data a forced load would delete (for the CLI confirmation)."""
    async with engine.connect() as conn:
        return await _operational_rows(conn)


async def load_dataset(
    engine: AsyncEngine, dataset: Dataset, *, force: bool = False
) -> LoadResult:
    """Replace the seeded tables with ``dataset`` unless it is already loaded."""
    digest = dataset.sha256()
    unchanged = LoadResult(changed=False, dataset_hash=digest, counts=dataset.counts())
    if not force:
        # Lock-free fast path: the common "already loaded" case blocks nobody.
        async with engine.connect() as conn:
            if await _loaded_hash(conn) == digest:
                return unchanged
    async with engine.begin() as conn:
        tables = _table_list(conn)
        await conn.execute(text(f"LOCK TABLE {tables} IN ACCESS EXCLUSIVE MODE"))
        # Re-check under the lock: a concurrent seed may have just loaded it.
        if not force and await _loaded_hash(conn) == digest:
            return unchanged
        busy = await _operational_rows(conn)
        if busy and not force:
            raise SeedRefused(
                f"{busy} operational rows reference the seeded data; use --force to "
                "clear them and reseed"
            )
        await conn.execute(text(f"TRUNCATE {tables}"))
        for name in TABLE_ORDER:
            table = Base.metadata.tables[name]
            rows = [_convert(table, row) for row in dataset.tables[name]]
            if rows:
                await conn.execute(insert(table), rows)
        await conn.execute(
            insert(SeedMeta),
            [
                {"key": HASH_KEY, "value": digest},
                {"key": "seed", "value": str(dataset.seed)},
                {"key": "as_of", "value": dataset.as_of},
            ],
        )
    return LoadResult(changed=True, dataset_hash=digest, counts=dataset.counts())


async def table_counts(engine: AsyncEngine) -> dict[str, int]:
    """Row counts of the seeded tables, for reports and tests."""
    counts: dict[str, int] = {}
    async with engine.connect() as conn:
        for name in TABLE_ORDER:
            table = Base.metadata.tables[name]
            counts[name] = (
                await conn.execute(select(func.count()).select_from(table))
            ).scalar_one()
    return counts
