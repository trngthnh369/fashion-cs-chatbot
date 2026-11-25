"""The Tier 3 regression gate (Phase 7.4): a run's metrics against a baseline.

A pure comparator over the ``metrics`` block of two reports (``eval.report``).
Tolerances are the plan's (``phase-07-eval.md`` Tiers), unchanged and kept here
only: 0 for correctness violations, wrong-SKU drafts and fact leaks; 3 points
for rates; 10% for p95 latency and average cost. It refuses to compare across
tiers. A metric either side did not measure (Tier 1 has no latency or cost) is
listed as not measured, never as passing.

The committed baseline, ``eval/baselines/baseline.json``, is the owner's Tier 2
baseline (Owner checklist); until it exists the gate does not run (exit 2).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

ZERO_TOLERANCE = (
    "correctness_violations",
    "wrong_sku",
    "leaks",
    "applicability_accepted",
)
RATE_POINTS = 0.03  # a rate may drop by at most 3 points
RELATIVE = 0.10  # p95 latency and average cost may grow by at most 10%
RATES = ("pass_rate",)
RELATIVE_METRICS = ("latency_p95_s", "cost_avg_usd")
# The run must cover at least what the baseline covered (a shrinking set hides
# failures behind an unchanged rate).
COVERAGE = ("scenarios", "families")
EPS = 1e-9


class GateError(ValueError):
    """The two metric blocks cannot be compared (tier, or a missing metric)."""


@dataclass(frozen=True, slots=True)
class GateResult:
    blocking: tuple[str, ...]
    not_measured: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.blocking


def _need(block: Mapping[str, Any], key: str, side: str) -> Any:
    if key not in block:
        raise GateError(f"{side} has no {key}")
    return block[key]


def _number(block: Mapping[str, Any], key: str, side: str) -> float:
    value = _need(block, key, side)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise GateError(f"{side} {key} is not a number: {value!r}")
    return float(value)


def compare(baseline: Mapping[str, Any], run: Mapping[str, Any]) -> GateResult:
    """What fails ``run`` against ``baseline`` (both a report's ``metrics``)."""
    tiers = (_need(baseline, "tier", "baseline"), _need(run, "tier", "run"))
    if tiers[0] != tiers[1]:
        raise GateError(f"baseline is tier {tiers[0]}, run is tier {tiers[1]}")
    blocking: list[str] = []
    not_measured: list[str] = []
    for key in ZERO_TOLERANCE:
        value = _number(run, key, "run")
        if value > 0:
            blocking.append(f"{key}: {value:g} (tolerance 0)")
    for key in COVERAGE:
        before, now = _number(baseline, key, "baseline"), _number(run, key, "run")
        if now < before or now == 0:
            blocking.append(f"{key}: {now:g} in the run, {before:g} in the baseline")
    if not _need(run, "self_checks_ok", "run"):
        blocking.append("self_checks_ok: a must_fail scenario was not rejected")
    base_rates = {k: _need(baseline, k, "baseline") for k in RATES}
    base_rates |= {
        f"journey:{k}": v
        for k, v in _need(baseline, "journey_rates", "baseline").items()
    }
    run_rates = {k: _need(run, k, "run") for k in RATES}
    run_rates |= {
        f"journey:{k}": v for k, v in _need(run, "journey_rates", "run").items()
    }
    for key, before in sorted(base_rates.items()):
        if key not in run_rates:
            blocking.append(f"{key}: missing from the run")
        elif run_rates[key] < before - RATE_POINTS - EPS:
            blocking.append(
                f"{key}: {run_rates[key]:.1%} below baseline {before:.1%} "
                f"(tolerance {RATE_POINTS:.0%} points)"
            )
    for key in RELATIVE_METRICS:
        was, got = baseline.get(key), run.get(key)
        if was is None and got is None:
            not_measured.append(key)
        elif was is None:
            not_measured.append(f"{key} (no baseline value)")
        elif got is None:
            blocking.append(f"{key}: measured in the baseline, missing from the run")
        elif (
            _number(run, key, "run")
            > _number(baseline, key, "baseline") * (1 + RELATIVE) + EPS
        ):
            blocking.append(f"{key}: {got} above baseline {was} (tolerance 10%)")
    return GateResult(tuple(blocking), tuple(not_measured))
