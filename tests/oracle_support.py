"""The hand-labelled oracle cases (``eval/oracle_cases.yaml``), for both test tiers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import yaml

from fashioncs.config import PROJECT_ROOT

CASES_FILE = PROJECT_ROOT / "eval" / "oracle_cases.yaml"
KINDS = ("price", "shipping", "returns")


def _aware(value: Any) -> datetime:
    at = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)


def load_cases() -> dict[str, list[dict[str, Any]]]:
    raw = yaml.safe_load(CASES_FILE.read_text(encoding="utf-8"))
    assert set(raw) == set(KINDS), sorted(raw)
    for cases in raw.values():
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids)), ids
        for case in cases:
            case["at"] = _aware(case["at"])
            assert case["why"], case["id"]
    return raw


def case_ids(kind: str) -> list[str]:
    return [c["id"] for c in load_cases()[kind]]
