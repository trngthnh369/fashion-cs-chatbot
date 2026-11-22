"""Owner-approved known gaps in the retrieval gate, and the ``eval ci`` ratchet.

``fashioncs eval retrieval`` stays strict: every gate cell below its threshold
fails it. ``fashioncs eval ci`` reads ``eval/known_gaps.yaml`` and lets a
listed cell sit below its threshold, but never below the value recorded when
the owner accepted the gap; any other failing cell, and any regression line,
still blocks. A gap is named on every run while it is open.

Adding, changing or removing a gap is the owner's decision, never an agent's:
``tests/unit/test_known_gaps.py`` pins the approved set, so an edit to the file
fails the suite until the owner changes that test too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from fashioncs.eval.retrieval_eval import EPS, GATED_VARIANTS, GATES

# The gate metrics a gap may name (all "at least" thresholds), and their gate key.
GAP_METRICS = {
    "kb_recall5": "kb_recall5_min",
    "kb_mrr": "kb_mrr_min",
    "product_recall5": "product_recall5_min",
}
CELL = r"^[a-z_]+\.[a-z0-9_]+$"


class KnownGapsError(ValueError):
    """``eval/known_gaps.yaml`` does not load: the ratchet would be unsound."""


class KnownGap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cell: str = Field(pattern=CELL)
    recorded: float  # the value when the owner accepted the gap: the ratchet floor
    threshold: float  # the gate's threshold for the cell, unchanged
    decided: date
    decision: str = Field(min_length=1)  # where the owner's decision is recorded

    @property
    def variant(self) -> str:
        return self.cell.split(".", 1)[0]

    @property
    def metric(self) -> str:
        return self.cell.split(".", 1)[1]

    @model_validator(mode="after")
    def _consistent(self) -> KnownGap:
        if self.variant not in GATED_VARIANTS:
            raise ValueError(f"{self.cell}: {self.variant} is not a gated variant")
        if self.metric not in GAP_METRICS:
            raise ValueError(f"{self.cell}: a gap names one of {sorted(GAP_METRICS)}")
        gate = GATES[GAP_METRICS[self.metric]]
        if abs(self.threshold - gate) > EPS:
            raise ValueError(f"{self.cell}: threshold {self.threshold}, gate {gate}")
        if self.recorded >= self.threshold:
            raise ValueError(f"{self.cell}: {self.recorded} meets its threshold")
        return self


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gaps: dict[str, dict[str, Any]] = {}


def load_known_gaps(path: Path) -> dict[str, KnownGap]:
    """The gaps by cell; a missing or malformed file fails loudly (no default)."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        parsed = _File.model_validate(raw)
        return {
            cell: KnownGap.model_validate({"cell": cell, **fields})
            for cell, fields in parsed.gaps.items()
        }
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise KnownGapsError(f"{path.name}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Ratchet:
    blocking: tuple[str, ...]
    open: tuple[tuple[KnownGap, float], ...]  # (gap, this run's value)
    closed: tuple[KnownGap, ...]  # listed, but the cell passes its threshold now

    @property
    def ok(self) -> bool:
        return not self.blocking


def value_of(report: Mapping[str, Any], gap: KnownGap) -> float:
    return float(report["metrics"]["variants"][gap.variant][gap.metric]["mean"])


def ratchet(
    report: Mapping[str, Any],
    failures: Sequence[str],
    gaps: Mapping[str, KnownGap],
) -> Ratchet:
    """Split the strict gate's failures into blocking ones and open known gaps.

    A failure line equal to a listed cell is an open gap while this run's value
    is at least its recorded value; below it, it blocks. Every other line blocks
    (a baseline regression line names its cell after ``regression ``, so it is
    never mistaken for the gap itself).
    """
    blocking: list[str] = []
    open_: list[tuple[KnownGap, float]] = []
    for line in failures:
        gap = gaps.get(line)
        if gap is None:
            blocking.append(line)
            continue
        value = value_of(report, gap)
        if value + EPS < gap.recorded:
            blocking.append(f"{line}: {value:.4f} below its recorded {gap.recorded}")
        else:
            open_.append((gap, value))
    closed = tuple(g for cell, g in gaps.items() if cell not in failures)
    return Ratchet(tuple(blocking), tuple(open_), closed)
