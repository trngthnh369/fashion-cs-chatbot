"""Embedding generations: the single source of which model, table and thresholds.

A generation's vector table is created by its own migration with the dimension as
a literal; the migration also inserts the ``embedding_generations`` row from these
values, and a test checks the two agree. Thresholds of the answer decision are
tuned on the golden dev split only and live here, per generation and route.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fashioncs.retrieval.encoder import EncoderSpec
from fashioncs.retrieval.models import BGE_M3, BGE_M3_ALONE


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Answer decision on calibrated signals (never on the RRF score).

    ``answer``: top dense cosine at least ``dense_answer``, or a lexical match ratio
    at least ``lexical_answer`` with the dense cosine at least ``dense_floor``.
    ``clarify``: dense at least ``dense_clarify`` or lexical at least
    ``lexical_clarify``. Otherwise abstain.
    """

    dense_answer: float
    dense_clarify: float
    dense_floor: float
    lexical_answer: float
    lexical_clarify: float


@dataclass(frozen=True, slots=True)
class Fusion:
    """Weights of the ranked lists in Reciprocal Rank Fusion (tuned on dev)."""

    dense: float = 1.0
    lexical: float = 1.0
    fuzzy: float = 1.0


MODES = ("accented", "unaccented", "english")
# Routes the retriever serves; each needs tuned thresholds and fusion weights.
SERVED_ROUTES = ("policy", "policy_faq", "product")


class UntunedGeneration(LookupError):
    """The generation lacks tuned values the serving path needs."""


@dataclass(frozen=True, slots=True)
class Generation:
    generation_id: int
    spec: EncoderSpec
    vector_table: str
    thresholds: dict[str, Thresholds] = field(default_factory=dict)
    # Keyed ``<route>:<mode>``; mode is whether the query carries accents.
    fusion: dict[str, Fusion] = field(default_factory=dict)
    # Dense hub penalty per ``<route>:<mode>`` (phase-03-rag.md, 2026-11-22): the
    # dense list is ordered by cosine minus weight x the chunk's hub score (its mean
    # cosine to every other non-product chunk of the build). Ordering only; absent
    # keys are 0, which leaves the dense order exactly as it was.
    dense_hub: dict[str, float] = field(default_factory=dict)
    # Exact scan below this many rows; an HNSW index is a new decision above it.
    exact_scan_max_rows: int = 5000

    def fusion_for(self, route: str, mode: str) -> Fusion:
        try:
            return self.fusion[f"{route}:{mode}"]
        except KeyError as exc:
            raise UntunedGeneration(self._missing(f"fusion {route}:{mode}")) from exc

    def dense_hub_for(self, route: str, mode: str) -> float:
        return self.dense_hub.get(f"{route}:{mode}", 0.0)

    def thresholds_for(self, route: str) -> Thresholds:
        try:
            return self.thresholds[route]
        except KeyError as exc:
            raise UntunedGeneration(self._missing(f"thresholds {route}")) from exc

    def is_tuned(self) -> bool:
        try:
            self.require_tuned()
        except UntunedGeneration:
            return False
        return True

    def require_tuned(self) -> None:
        """Fail at startup, not at the first query, when a tuned value is missing."""
        missing = [f"thresholds {r}" for r in SERVED_ROUTES if r not in self.thresholds]
        missing += [
            f"fusion {r}:{m}"
            for r in SERVED_ROUTES
            for m in MODES
            if f"{r}:{m}" not in self.fusion
        ]
        if missing:
            raise UntunedGeneration(self._missing(", ".join(missing)))

    def _missing(self, what: str) -> str:
        return (
            f"generation {self.generation_id} has no {what}; "
            "run `uv run fashioncs eval tune` on the dev split"
        )


THRESHOLDS_DIR = Path(__file__).parent / "thresholds"


def _tuned(generation_id: int) -> dict[str, Any]:
    path = THRESHOLDS_DIR / f"g{generation_id}.json"
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_thresholds(generation_id: int) -> dict[str, Thresholds]:
    """Tuned thresholds (``thresholds/g<N>.json``, written by ``eval tune``)."""
    routes = _tuned(generation_id).get("routes", {})
    return {route: Thresholds(**values) for route, values in routes.items()}


def load_fusion(generation_id: int) -> dict[str, Fusion]:
    raw = _tuned(generation_id).get("fusion", {})
    return {key: Fusion(**values) for key, values in raw.items()}


DENSE_HUB_MAX = 1.0


def load_dense_hub(generation_id: int) -> dict[str, float]:
    """The dense hub weights; an unknown key or a weight out of range fails loudly."""
    raw = _tuned(generation_id).get("dense_hub", {})
    if not isinstance(raw, dict):
        raise ValueError(f"g{generation_id}.json dense_hub must be a mapping")
    out: dict[str, float] = {}
    for key, value in raw.items():
        route, _, mode = str(key).partition(":")
        if route not in SERVED_ROUTES or mode not in MODES:
            raise ValueError(f"g{generation_id}.json dense_hub: unknown key {key!r}")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(
                f"g{generation_id}.json dense_hub[{key!r}] must be a number"
            )
        if not 0.0 <= float(value) <= DENSE_HUB_MAX:
            raise ValueError(
                f"g{generation_id}.json dense_hub[{key!r}] must be in "
                f"[0, {DENSE_HUB_MAX}]"
            )
        out[key] = float(value)
    return out


def generation_1() -> Generation:
    return Generation(
        generation_id=1,
        spec=BGE_M3,
        vector_table="kb_vectors_g1",
        thresholds=load_thresholds(1),
        fusion=load_fusion(1),
        dense_hub=load_dense_hub(1),
    )


def generation_2() -> Generation:
    """Generation 1's weights with every text embedded alone (migration 0007)."""
    return Generation(
        generation_id=2,
        spec=BGE_M3_ALONE,
        vector_table="kb_vectors_g2",
        thresholds=load_thresholds(2),
        fusion=load_fusion(2),
        dense_hub=load_dense_hub(2),
    )
