"""The generated dataset: rows per table, plain JSON values, canonical serialisation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Any

from fashioncs.data.spec import VN_TZ

Row = dict[str, Any]

# Load order: parents before children.
TABLE_ORDER: tuple[str, ...] = (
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


@dataclass(frozen=True, slots=True)
class Dataset:
    """Rows per table in a stable order; every value is JSON-serialisable."""

    seed: int
    as_of: str
    tables: dict[str, list[Row]]

    def canonical_json(self) -> bytes:
        """Byte-stable serialisation: sorted keys, no whitespace variance."""
        payload = {
            "seed": self.seed,
            "as_of": self.as_of,
            "tables": {name: self.tables[name] for name in TABLE_ORDER},
        }
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    def sha256(self) -> str:
        """Content hash used for determinism checks and idempotent seeding."""
        return hashlib.sha256(self.canonical_json()).hexdigest()

    def counts(self) -> dict[str, int]:
        return {name: len(self.tables[name]) for name in TABLE_ORDER}


def iso_utc(moment: datetime) -> str:
    """Aware datetime -> ``YYYY-MM-DDTHH:MM:SSZ``."""
    if moment.tzinfo is None:
        raise ValueError("naive datetime")
    return moment.astimezone(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


ISO_UTC_LENGTH = len("2026-01-01T00:00:00Z")


@lru_cache(maxsize=65_536)
def parse_utc(value: str) -> datetime:
    """Inverse of ``iso_utc``; strict about the shape, cached (values repeat a lot)."""
    if len(value) != ISO_UTC_LENGTH or not value.endswith("Z"):
        raise ValueError(f"not an iso_utc timestamp: {value!r}")
    return datetime.fromisoformat(value)


def vn_date(moment: datetime) -> date:
    """The Vietnam-local calendar date of an instant."""
    return moment.astimezone(VN_TZ).date()
