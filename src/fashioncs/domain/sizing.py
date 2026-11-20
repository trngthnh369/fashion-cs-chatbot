"""Size recommendation from fit bands: deterministic, explainable, never a guess.

Signals are the customer's height, weight and usual size (a usual size counts only
when it exists in the style's size line). Fewer than two signals is not enough to
recommend anything: the caller gets the list of fields to ask for instead.

Scoring: each size scores one point per signal it satisfies (height inside its
height band, weight inside its weight band, usual size equal to it). The best score
wins; ties are broken by the fit preference (snug -> smaller, loose -> larger),
then by the distance of the body signals to the band centres, then towards the
larger size. When no band holds any signal, the nearest band is returned with
``low`` confidence and reason ``outside_chart``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

MIN_SIGNALS = 2
MAX_ALTERNATIVES = 2
SIGNAL_FIELDS = ("height_cm", "weight_kg", "usual_size")


class FitPref(StrEnum):
    SNUG = "snug"
    REGULAR = "regular"
    LOOSE = "loose"


class Confidence(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SizeReason(StrEnum):
    ONE_SIZE = "one_size"
    ALL_SIGNALS_AGREE = "all_signals_agree"
    BETWEEN_SIZES = "between_sizes"
    SIGNALS_DISAGREE = "signals_disagree"
    OUTSIDE_CHART = "outside_chart"


@dataclass(frozen=True, slots=True)
class FitBand:
    """Inclusive height and weight ranges of one size."""

    size: str
    height_min: int
    height_max: int
    weight_min: int
    weight_max: int

    def holds_height(self, height: int) -> bool:
        return self.height_min <= height <= self.height_max

    def holds_weight(self, weight: int) -> bool:
        return self.weight_min <= weight <= self.weight_max

    def distance(self, height: int | None, weight: int | None) -> float:
        """Distance of the body signals to the band centre, in half-widths."""
        total = 0.0
        if height is not None:
            total += _normalised(height, self.height_min, self.height_max)
        if weight is not None:
            total += _normalised(weight, self.weight_min, self.weight_max)
        return total


def _normalised(value: int, low: int, high: int) -> float:
    half = max((high - low) / 2, 1.0)
    return abs(value - (low + high) / 2) / half


@dataclass(frozen=True, slots=True)
class SizeAdvice:
    size: str
    confidence: Confidence
    alternatives: tuple[str, ...]
    reason: SizeReason


@dataclass(frozen=True, slots=True)
class NeedsMoreInfo:
    fields: tuple[str, ...]


def recommend(
    bands: Sequence[FitBand],
    *,
    height_cm: int | None = None,
    weight_kg: int | None = None,
    usual_size: str | None = None,
    fit_pref: FitPref | None = None,
) -> SizeAdvice | NeedsMoreInfo:
    """Recommend one of ``bands`` (ordered smallest first, sizes the style has)."""
    if not bands:
        raise ValueError("no fit bands to recommend from")
    if len(bands) == 1:
        return SizeAdvice(bands[0].size, Confidence.HIGH, (), SizeReason.ONE_SIZE)
    sizes = [b.size for b in bands]
    usual = usual_size if usual_size in sizes else None
    given = {
        "height_cm": height_cm is not None,
        "weight_kg": weight_kg is not None,
        "usual_size": usual is not None,
    }
    signal_count = sum(given.values())
    if signal_count < MIN_SIGNALS:
        return NeedsMoreInfo(tuple(f for f in SIGNAL_FIELDS if not given[f]))

    scores = [_score(b, height_cm, weight_kg, usual) for b in bands]
    best = max(scores)
    if best == 0:
        nearest = min(
            range(len(bands)),
            key=lambda i: (bands[i].distance(height_cm, weight_kg), -i),
        )
        return SizeAdvice(
            sizes[nearest],
            Confidence.LOW,
            _neighbours(sizes, nearest),
            SizeReason.OUTSIDE_CHART,
        )
    tied = [i for i, s in enumerate(scores) if s == best]
    chosen = _break_tie(tied, bands, height_cm, weight_kg, fit_pref)
    if best == signal_count and len(tied) == 1:
        confidence, reason = Confidence.HIGH, SizeReason.ALL_SIGNALS_AGREE
    elif best == signal_count:
        confidence, reason = Confidence.MEDIUM, SizeReason.BETWEEN_SIZES
    else:
        confidence, reason = Confidence.LOW, SizeReason.SIGNALS_DISAGREE
    others = [sizes[i] for i in tied if i != chosen]
    others += [s for s in _neighbours(sizes, chosen) if s not in others]
    return SizeAdvice(
        sizes[chosen], confidence, tuple(others[:MAX_ALTERNATIVES]), reason
    )


def _score(
    band: FitBand, height: int | None, weight: int | None, usual: str | None
) -> int:
    return (
        int(height is not None and band.holds_height(height))
        + int(weight is not None and band.holds_weight(weight))
        + int(usual == band.size)
    )


def _break_tie(
    tied: list[int],
    bands: Sequence[FitBand],
    height: int | None,
    weight: int | None,
    fit_pref: FitPref | None,
) -> int:
    if len(tied) == 1:
        return tied[0]
    if fit_pref is FitPref.SNUG:
        return tied[0]
    if fit_pref is FitPref.LOOSE:
        return tied[-1]
    return min(tied, key=lambda i: (bands[i].distance(height, weight), -i))


def _neighbours(sizes: list[str], index: int) -> tuple[str, ...]:
    """The next size up, then the next size down."""
    around = [index + 1, index - 1]
    return tuple(sizes[i] for i in around if 0 <= i < len(sizes))
