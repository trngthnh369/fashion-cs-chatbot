"""The frozen synthetic world in an in-memory SQLite database, queried in plain SQL.

The rows are the generated tables (``Dataset.tables``), copied as they are:
lists and mappings become JSON text, booleans 0 or 1, timestamps stay ISO
strings and are compared after parsing, never as text.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

# The tables the oracle reads; a missing one fails at load, not at first query.
TABLES = (
    "categories",
    "styles",
    "variants",
    "locations",
    "stock",
    "prices",
    "promotions",
    "size_charts",
    "size_fit_rules",
    "shipping_rules",
    "customers",
    "orders",
    "order_lines",
    "order_events",
)
JSON_COLUMNS = frozenset({"scope_values", "promo_ids", "occasion_tags"})
IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")


class SnapshotError(ValueError):
    """The world handed to the oracle is not the shape it reads."""


def instant(value: str | None) -> datetime | None:
    """An ISO timestamp of the snapshot as an aware UTC datetime."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise SnapshotError(f"timestamp without a zone: {value!r}")
    return parsed.astimezone(UTC)


def _cell(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return int(value)
    return value


class Snapshot:
    """Read-only SQL over a copy of the generated tables."""

    def __init__(self, tables: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        if missing := [t for t in TABLES if t not in tables]:
            raise SnapshotError(f"the world lacks tables {missing}")
        self._db = sqlite3.connect(":memory:")
        self._db.row_factory = sqlite3.Row
        for name in TABLES:
            self._load(name, tables[name])

    def _load(self, name: str, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            raise SnapshotError(f"table {name} is empty")
        columns = list(rows[0])
        if bad := [c for c in (name, *columns) if not IDENTIFIER.fullmatch(c)]:
            raise SnapshotError(f"not a plain identifier: {bad}")
        cols = ", ".join(f'"{c}"' for c in columns)
        marks = ", ".join("?" for _ in columns)
        # Names are checked identifiers (TABLES, the generator's columns); every
        # value is a bound parameter.
        self._db.execute(f'CREATE TABLE "{name}" ({cols})')
        self._db.executemany(
            f'INSERT INTO "{name}" ({cols}) VALUES ({marks})',  # noqa: S608
            [[_cell(row[c]) for c in columns] for row in rows],
        )

    def rows(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        out = []
        for row in self._db.execute(sql, params):
            item = dict(row)
            for column in JSON_COLUMNS & set(item):
                item[column] = json.loads(item[column])
            out.append(item)
        return out

    def one(self, sql: str, *params: Any) -> dict[str, Any] | None:
        found = self.rows(sql, *params)
        if len(found) > 1:
            raise SnapshotError(f"{len(found)} rows where one was expected")
        return found[0] if found else None
