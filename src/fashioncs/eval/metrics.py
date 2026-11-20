"""Ranking metrics and the cluster bootstrap used by every retrieval report."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261120


def recall_at(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Found relevant ids in the top ``k``, over ``min(len(relevant), k)``."""
    if not relevant:
        return 0.0
    wanted = set(relevant)
    found = len(wanted & set(ranked[:k]))
    return found / min(len(wanted), k)


def reciprocal_rank(ranked: Sequence[str], relevant: Sequence[str]) -> float:
    wanted = set(relevant)
    for index, item in enumerate(ranked, start=1):
        if item in wanted:
            return 1.0 / index
    return 0.0


def ndcg_at(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    wanted = set(relevant)
    gain = sum(
        1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in wanted
    )
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(wanted), k)))
    return gain / ideal if ideal else 0.0


@dataclass(frozen=True, slots=True)
class Interval:
    mean: float
    low: float
    high: float
    n: int

    def as_dict(self, digits: int | None = 4) -> dict[str, float]:
        """Rounded for reports; ``digits=None`` keeps exact values for gates."""

        def r(x: float) -> float:
            return x if digits is None else round(x, digits)

        return {
            "mean": r(self.mean),
            "low": r(self.low),
            "high": r(self.high),
            "n": self.n,
        }


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def cluster_bootstrap(
    values: Mapping[str, float],
    clusters: Mapping[str, str],
    statistic: Callable[[Sequence[float]], float] | None = None,
) -> Interval:
    """95% interval of the mean, resampling whole clusters (``group_id``)."""
    stat = statistic or (lambda xs: sum(xs) / len(xs) if xs else 0.0)
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for key, value in values.items():
        by_cluster[clusters[key]].append(value)
    names = sorted(by_cluster)
    point = stat(list(values.values()))
    if not names:
        return Interval(0.0, 0.0, 0.0, 0)
    rng = random.Random(BOOTSTRAP_SEED)  # noqa: S311 - reproducible resampling
    draws: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample: list[float] = []
        for _ in names:
            sample.extend(by_cluster[rng.choice(names)])
        draws.append(stat(sample))
    return Interval(
        point, _percentile(draws, 0.025), _percentile(draws, 0.975), len(values)
    )


def paired_difference(
    a: Mapping[str, float], b: Mapping[str, float], clusters: Mapping[str, str]
) -> Interval:
    """Interval of mean(a - b) over shared keys, cluster-resampled."""
    shared = sorted(set(a) & set(b))
    return cluster_bootstrap({k: a[k] - b[k] for k in shared}, clusters)


def p95(values: Sequence[float]) -> float:
    return _percentile(values, 0.95)


def p50(values: Sequence[float]) -> float:
    return _percentile(values, 0.5)
