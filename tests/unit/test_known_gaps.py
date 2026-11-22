"""The known-gaps file holds exactly what the owner approved, and the ratchet holds."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from fashioncs.config import PROJECT_ROOT
from fashioncs.eval.known_gaps import (
    KnownGapsError,
    load_known_gaps,
    ratchet,
)

KNOWN_GAPS = PROJECT_ROOT / "eval" / "known_gaps.yaml"
# Changed by the owner only: an agent adding a gap must not make the suite pass.
OWNER_APPROVED = {
    # cell: (recorded, threshold, decided), the coordinator decision on s40
    "typo.kb_mrr": (0.7449, 0.75, date(2026, 11, 22)),
}


def _report(**cells: float) -> dict[str, Any]:
    variants: dict[str, dict[str, Any]] = {}
    for cell, mean in cells.items():
        variant, metric = cell.split("__")
        variants.setdefault(variant, {})[metric] = {"mean": mean}
    return {"metrics": {"variants": variants}}


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "known_gaps.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_the_file_holds_exactly_the_gaps_the_owner_approved() -> None:
    gaps = load_known_gaps(KNOWN_GAPS)

    assert {
        cell: (g.recorded, g.threshold, g.decided) for cell, g in gaps.items()
    } == OWNER_APPROVED
    for gap in gaps.values():
        assert (PROJECT_ROOT / gap.decision.split(",", 1)[0]).is_file()


def test_a_gap_at_its_recorded_value_is_open_not_blocking() -> None:
    gaps = load_known_gaps(KNOWN_GAPS)

    result = ratchet(_report(typo__kb_mrr=0.7449), ["typo.kb_mrr"], gaps)

    assert result.ok
    assert [(g.cell, v) for g, v in result.open] == [("typo.kb_mrr", 0.7449)]


def test_a_gap_below_its_recorded_value_blocks() -> None:
    gaps = load_known_gaps(KNOWN_GAPS)

    result = ratchet(_report(typo__kb_mrr=0.7448), ["typo.kb_mrr"], gaps)

    assert result.blocking == ("typo.kb_mrr: 0.7448 below its recorded 0.7449",)


def test_other_cells_and_regression_lines_still_block() -> None:
    gaps = load_known_gaps(KNOWN_GAPS)
    failures = [
        "typo.kb_mrr",
        "regression typo.kb_mrr: 0.7449 -> 0.7300",
        "accented.kb_mrr",
    ]

    result = ratchet(_report(typo__kb_mrr=0.7449), failures, gaps)

    assert result.blocking == tuple(failures[1:])


def test_a_gap_whose_cell_passes_is_reported_closed() -> None:
    gaps = load_known_gaps(KNOWN_GAPS)

    result = ratchet(_report(typo__kb_mrr=0.76), [], gaps)

    assert result.ok
    assert [g.cell for g in result.closed] == ["typo.kb_mrr"]


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (
            "gaps:\n  typo.kb_mrr: {recorded: 0.70, threshold: 0.7, decided: "
            "2026-11-22, decision: x}\n",
            "gate 0.75",
        ),
        (
            "gaps:\n  typo.kb_mrr: {recorded: 0.76, threshold: 0.75, decided: "
            "2026-11-22, decision: x}\n",
            "meets its threshold",
        ),
        (
            "gaps:\n  typo.false_abstain: {recorded: 0.1, threshold: 0.05, decided: "
            "2026-11-22, decision: x}\n",
            "a gap names one of",
        ),
        (
            "gaps:\n  english.kb_mrr: {recorded: 0.7, threshold: 0.75, decided: "
            "2026-11-22, decision: x}\n",
            "not a gated variant",
        ),
        ("gaps:\n  typo.kb_mrr: {recorded: 0.7, threshold: 0.75}\n", "decided"),
        ("gap: {}\n", "gap"),
    ],
)
def test_a_malformed_file_does_not_load(tmp_path: Path, body: str, why: str) -> None:
    with pytest.raises(KnownGapsError, match=why):
        load_known_gaps(_write(tmp_path, body))


def test_a_missing_file_does_not_load(tmp_path: Path) -> None:
    with pytest.raises(KnownGapsError):
        load_known_gaps(tmp_path / "absent.yaml")
