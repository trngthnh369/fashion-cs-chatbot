"""Tier 1 retrieval evaluation, threshold tuning and the CI gate (Phase 3, 3.10).

``collect`` runs the real hybrid path (SQL filters, lexical, fuzzy, dense, RRF,
expansion) once per item and variant with a permissive decision, recording the
served clause list and the calibrated signals. The answer decision is then
recomputed from the signals, so tuning (dev split only) and gating share one run.

What Phase 3 grades: retrieval of the evidence, and the retrieval decision
(answer / clarify / abstain). The response action (ask a condition, correct a
premise) is graded with the engine in Phase 4/7: here a hard negative is wrongly
answered only when it is ``not_covered`` and the decision is ``answer``, or when it
is answered without its evidence in the top 5.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, time
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from fashioncs.eval.context import VN
from fashioncs.eval.golden import GoldenItem, Kind, canonical_ids
from fashioncs.eval.metrics import (
    cluster_bootstrap,
    ndcg_at,
    recall_at,
    reciprocal_rank,
)
from fashioncs.retrieval.generations import MODES, Fusion, Thresholds
from fashioncs.retrieval.search import (
    TOP_CLAUSES,
    Pin,
    ProductFilters,
    RankLists,
    Retriever,
    Signals,
    decide,
    fused_order,
)
from fashioncs.tools.ports import Decision

GATED_VARIANTS = ("accented", "no_accent", "teencode", "typo")
ALL_VARIANTS = (*GATED_VARIANTS, "english")
NO_EVIDENCE = "not_covered"

# Initial gate thresholds (plan 3.10); revised only from dev evidence with owner
# approval. Rates are the plan's "k of 80" counts.
GATES = {
    "kb_recall5_min": 0.90,
    "kb_mrr_min": 0.75,
    "product_recall5_min": 0.85,
    "variant_gap_max": 0.05,
    "hard_negative_wrong_max": 8 / 80,
    "off_topic_wrong_max": 4 / 80,
    "false_abstain_max": 0.10,
}
BASELINE_TOLERANCE = 0.005
# Gate re-spec of 2026-11-22 (plan.md, phase-03-rag.md): restoring accents and
# reading teencode is the understanding step's job, so on the deterministic path
# the ranking cells of these variants are a reported floor, logged and never a
# publish blocker; ``eval.e2e`` holds them to the same thresholds end to end.
# Their error budgets and product recall still block here.
FLOOR_VARIANTS = ("no_accent", "teencode")
FLOOR_METRICS = ("kb_recall5", "kb_mrr", "kb_ndcg10", "variant_gap")
OFF_TOPIC_MAX = GATES["off_topic_wrong_max"]
# Float slack for the comparisons: 1.0 - 0.95 is 0.050000000000000044.
EPS = 1e-9


def lower_is_better(metric: str) -> bool:
    """Error rates improve downwards; every other metric upwards."""
    return metric.endswith("_wrong") or metric == "false_abstain"


@dataclass(frozen=True, slots=True)
class Record:
    query_id: str
    group: str
    kind: str
    subtype: str | None
    variant: str
    route: str
    mode: str
    evidence: tuple[str, ...]
    lists: RankLists
    signals: Signals
    ranked: tuple[str, ...] = ()  # fused order, set by ``apply_fusion``
    alternatives: tuple[tuple[str, ...], ...] = ()

    @property
    def key(self) -> str:
        return f"{self.query_id}:{self.variant}:{self.route}"


def route_of(item: GoldenItem) -> str:
    return "product" if item.kind is Kind.PRODUCT else "policy_faq"


def query_texts(
    items: Iterable[GoldenItem], variants: Sequence[str] = ALL_VARIANTS
) -> list[str]:
    """The distinct query texts ``collect`` sends, in a stable order."""
    texts = (item.variants[v] for item, _ in _jobs(items) for v in variants)
    return list(dict.fromkeys(texts))


def _jobs(items: Iterable[GoldenItem]) -> list[tuple[GoldenItem, str]]:
    """Off-topic queries are sent to both routes: each must abstain on its own."""
    jobs: list[tuple[GoldenItem, str]] = []
    for item in items:
        jobs.append((item, route_of(item)))
        if item.kind is Kind.OFF_TOPIC:
            jobs.append((item, "product"))
    return jobs


def _filters(item: GoldenItem) -> ProductFilters:
    at = datetime.combine(item.as_of, time(12), tzinfo=VN)
    raw: Mapping[str, Any] = item.filters or {}
    return ProductFilters(
        at=at,
        category=raw.get("category"),
        gender=raw.get("gender"),
        color=raw.get("color"),
        size=raw.get("size"),
        max_price=raw.get("max_price"),
        occasion=raw.get("occasion"),
    )


def evidence_sets(record: Record) -> tuple[tuple[str, ...], ...]:
    """The evidence and its accepted alternatives; an item scores its best set."""
    return (record.evidence, *record.alternatives)


def best_recall(record: Record, k: int) -> float:
    return max(recall_at(record.ranked, s, k) for s in evidence_sets(record))


def best_rr(record: Record) -> float:
    return max(reciprocal_rank(record.ranked, s) for s in evidence_sets(record))


async def collect(
    session: AsyncSession,
    retriever: Retriever,
    pin: Pin,
    items: Iterable[GoldenItem],
    variants: Sequence[str] = ALL_VARIANTS,
    restored: Mapping[str, str | None] | None = None,
) -> list[Record]:
    """One record per item, route and variant.

    ``restored`` maps a query text to the understanding step's accepted accent
    restoration (``eval.e2e``); retrieval then embeds it and takes its query mode
    from it, as ``Retriever.retrieve`` does in serving. Without it, the
    deterministic path.
    """
    records: list[Record] = []
    for item, route in _jobs(items):
        for variant in variants:
            query = item.variants[variant]
            # Indexed, not .get: a text missing from the run must fail loudly.
            normalized = restored[query] if restored is not None else None
            rows, lists, prepared = await retriever.candidates(
                session,
                pin,
                route,
                query,
                item.as_of,
                filters=_filters(item) if route == "product" else None,
                normalized_query=normalized,
            )
            records.append(
                Record(
                    query_id=item.query_id,
                    group=f"{item.family}|{item.group_id}",
                    kind=item.kind.value,
                    subtype=item.subtype,
                    variant=variant,
                    route=route,
                    mode=retriever.mode(normalized or query),
                    evidence=tuple(canonical_ids(item.evidence)),
                    alternatives=tuple(
                        tuple(canonical_ids(group)) for group in item.alternatives
                    ),
                    lists=lists,
                    signals=Retriever.signals(rows, prepared),
                )
            )
    return records


def apply_fusion(
    records: Sequence[Record], fusion: Mapping[str, Fusion]
) -> list[Record]:
    """Records with the served order under ``fusion`` (``<route>:<mode>`` keys)."""
    out: list[Record] = []
    for r in records:
        weights = fusion.get(f"{r.route}:{r.mode}", Fusion())
        keys = fused_order(r.lists, weights, TOP_CLAUSES)
        out.append(replace(r, ranked=tuple(canonical_ids(k[1] for k in keys))))
    return out


# Relative weights, so the grid spans dense-dominant to lexical-dominant fusion:
# on unaccented queries the folded lexical list beats dense (0.587 against 0.317
# recall@5 on dev), which dense weights of 1 or more could not express.
FUSION_GRID = [
    Fusion(dense, lexical, fuzzy)
    for dense in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    for lexical in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    for fuzzy in (0.0, 0.5, 1.0)
    if dense or lexical
]


def tune_fusion(records: Sequence[Record]) -> tuple[dict[str, Fusion], dict[str, Any]]:
    """Per route and mode: the weights with the best MRR, then recall@5 (dev).

    Rows are grouped by the mode of the query text, so the English variants tune
    the English weights and never the unaccented ones.
    """
    chosen: dict[str, Fusion] = {}
    report: dict[str, Any] = {}
    rows = [r for r in records if r.evidence]
    for key in sorted({f"{r.route}:{r.mode}" for r in rows}):
        group = [r for r in rows if f"{r.route}:{r.mode}" == key]
        best: tuple[tuple[float, float], Fusion] | None = None
        for fusion in FUSION_GRID:
            fused = apply_fusion(group, {key: fusion})
            mrr = sum(best_rr(r) for r in fused) / len(fused)
            rec = sum(best_recall(r, 5) for r in fused) / len(fused)
            if best is None or (mrr, rec) > best[0]:
                best = ((mrr, rec), fusion)
        if best is None:  # FUSION_GRID is never empty
            raise ValueError("empty fusion grid")
        chosen[key] = best[1]
        report[key] = {
            "weights": asdict(best[1]),
            "dev_mrr": round(best[0][0], 4),
            "dev_recall5": round(best[0][1], 4),
            "n": len(group),
        }
    for mode in MODES:
        if f"policy_faq:{mode}" in chosen:
            chosen[f"policy:{mode}"] = chosen[f"policy_faq:{mode}"]
    return chosen, report


def _decision(record: Record, thresholds: Mapping[str, Thresholds]) -> Decision:
    return decide(record.signals, thresholds[record.route])


def _wrongly_answered(record: Record, decision: Decision) -> bool:
    if decision is not Decision.ANSWER:
        return False
    if record.kind == Kind.OFF_TOPIC.value or record.subtype == NO_EVIDENCE:
        return True
    top = set(record.ranked[:5])
    return not any(set(group) & top for group in evidence_sets(record))


def _rate(values: Mapping[str, float], groups: Mapping[str, str]) -> dict[str, float]:
    # Exact means: the gate and the baseline compare these, reports round them.
    return cluster_bootstrap(values, groups).as_dict(digits=None)


def _pick(
    records: Sequence[Record], variant: str, kind: str, route: str | None = None
) -> list[Record]:
    return [
        r
        for r in records
        if r.variant == variant
        and r.kind == kind
        and (route is None or r.route == route)
    ]


def _wrong_rate(
    rows: Sequence[Record], decisions: Mapping[str, Decision], groups: Mapping[str, str]
) -> dict[str, float]:
    return _rate(
        {r.key: float(_wrongly_answered(r, decisions[r.key])) for r in rows}, groups
    )


def _variant_metrics(
    records: Sequence[Record],
    variant: str,
    decisions: Mapping[str, Decision],
    groups: Mapping[str, str],
) -> dict[str, Any]:
    kb = _pick(records, variant, "answerable")
    products = _pick(records, variant, "product")
    hard = _pick(records, variant, "hard_negative")
    answerable = [r for r in (*kb, *products, *hard) if r.evidence]

    def ranking(rows: Sequence[Record], metric: Any) -> dict[str, float]:
        return _rate({r.key: metric(r) for r in rows if r.evidence}, groups)

    return {
        "kb_recall5": ranking(kb, lambda r: best_recall(r, 5)),
        "kb_mrr": ranking(kb, best_rr),
        "kb_ndcg10": ranking(
            kb, lambda r: max(ndcg_at(r.ranked, s, 10) for s in evidence_sets(r))
        ),
        "product_recall5": ranking(
            products, lambda r: recall_at(r.ranked, r.evidence, 5)
        ),
        "hard_negative_evidence_recall5": ranking(hard, lambda r: best_recall(r, 5)),
        "hard_negative_wrong": _wrong_rate(hard, decisions, groups),
        "off_topic_wrong": _wrong_rate(
            _pick(records, variant, "off_topic", "policy_faq"), decisions, groups
        ),
        "product_off_topic_wrong": _wrong_rate(
            _pick(records, variant, "off_topic", "product"), decisions, groups
        ),
        "false_abstain": _rate(
            {r.key: float(decisions[r.key] is Decision.ABSTAIN) for r in answerable},
            groups,
        ),
    }


def score(
    records: Sequence[Record], thresholds: Mapping[str, Thresholds]
) -> dict[str, Any]:
    """Metrics with cluster-bootstrap intervals, per subset and variant."""
    groups = {r.key: r.group for r in records}
    decisions = {r.key: _decision(r, thresholds) for r in records}
    return {
        "variants": {
            v: _variant_metrics(records, v, decisions, groups) for v in ALL_VARIANTS
        }
    }


def gate(metrics: Mapping[str, Any]) -> list[str]:
    """Failures of the absolute gate on the gated variants (empty when it holds)."""
    failures: list[str] = []
    variants = metrics["variants"]
    accented = variants["accented"]
    for variant in GATED_VARIANTS:
        m = {name: value["mean"] for name, value in variants[variant].items()}
        checks = [
            ("kb_recall5", m["kb_recall5"] >= GATES["kb_recall5_min"] - EPS),
            ("kb_mrr", m["kb_mrr"] >= GATES["kb_mrr_min"] - EPS),
            (
                "product_recall5",
                m["product_recall5"] >= GATES["product_recall5_min"] - EPS,
            ),
            (
                "hard_negative_wrong",
                m["hard_negative_wrong"] <= GATES["hard_negative_wrong_max"] + EPS,
            ),
            ("off_topic_wrong", m["off_topic_wrong"] <= OFF_TOPIC_MAX + EPS),
            (
                "product_off_topic_wrong",
                m["product_off_topic_wrong"] <= OFF_TOPIC_MAX + EPS,
            ),
            ("false_abstain", m["false_abstain"] <= GATES["false_abstain_max"] + EPS),
        ]
        if variant in ("no_accent", "teencode"):
            gap = accented["kb_recall5"]["mean"] - m["kb_recall5"]
            checks.append(("variant_gap", gap <= GATES["variant_gap_max"] + EPS))
        failures += [f"{variant}.{name}" for name, ok in checks if not ok]
    return failures


def is_floor(cell: str) -> bool:
    """Whether a gate or regression line (``<variant>.<metric>[: ...]``) is floor."""
    variant, _, rest = cell.removeprefix("regression ").partition(".")
    return variant in FLOOR_VARIANTS and rest.split(":", 1)[0] in FLOOR_METRICS


def deterministic_gate(
    metrics: Mapping[str, Any], baseline: Mapping[str, Any] | None = None
) -> tuple[list[str], list[str]]:
    """``(blocking, floor)``: the publish gate of the deterministic path.

    Every ``gate`` failure and baseline regression blocks, except the floor cells
    (``FLOOR_VARIANTS`` x ``FLOOR_METRICS``), which are returned to be reported.
    """
    found = gate(metrics)
    if baseline is not None:
        found += [f"regression {r}" for r in regressions(metrics, baseline)]
    blocking = [f for f in found if not is_floor(f)]
    return blocking, [f for f in found if is_floor(f)]


def regressions(metrics: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[str]:
    """Metrics that moved the wrong way against the committed dev baseline."""
    out: list[str] = []
    for variant, values in metrics["variants"].items():
        for name, interval in values.items():
            old = baseline["variants"].get(variant, {}).get(name)
            if old is None:
                continue
            delta = interval["mean"] - old["mean"]
            limit = BASELINE_TOLERANCE + EPS
            worse = delta > limit if lower_is_better(name) else -delta > limit
            if worse:
                out.append(
                    f"{variant}.{name}: {old['mean']:.4f} -> {interval['mean']:.4f}"
                )
    return out


# --- threshold tuning (dev split only) ---------------------------------------------

DENSE_GRID = [round(0.30 + 0.01 * i, 2) for i in range(61)]
LEXICAL_GRID = [0.5, 0.6, 0.67, 0.75, 0.8, 0.9, 1.0]


def _route_objective(
    records: Sequence[Record], thresholds: Thresholds
) -> tuple[float, float, float, float]:
    """(answer rate, off-topic wrong, hard-negative wrong, false abstain)."""
    answered = wrong_off = wrong_hard = abstained = 0
    n_ans = n_off = n_hard = 0
    for r in records:
        d = decide(r.signals, thresholds)
        if r.kind == "off_topic":
            n_off += 1
            wrong_off += _wrongly_answered(r, d)
        elif r.kind == "hard_negative":
            n_hard += 1
            wrong_hard += _wrongly_answered(r, d)
            if r.evidence:
                n_ans += 1
                answered += d is Decision.ANSWER
                abstained += d is Decision.ABSTAIN
        else:
            n_ans += 1
            answered += d is Decision.ANSWER
            abstained += d is Decision.ABSTAIN
    return (
        answered / max(n_ans, 1),
        wrong_off / max(n_off, 1),
        wrong_hard / max(n_hard, 1),
        abstained / max(n_ans, 1),
    )


def _worst_variant(
    by_variant: Sequence[Sequence[Record]], thresholds: Thresholds
) -> tuple[float, float, float, float]:
    """Mean answer rate, and the worst error rates of any gated variant.

    The gate holds each variant to the budgets, so tuning must as well: a pooled
    budget lets good accented results hide a failing unaccented subset.
    """
    scores = [_route_objective(rows, thresholds) for rows in by_variant]
    return (
        sum(s[0] for s in scores) / len(scores),
        max(s[1] for s in scores),
        max(s[2] for s in scores),
        max(s[3] for s in scores),
    )


def tune(records: Sequence[Record]) -> tuple[dict[str, Thresholds], dict[str, Any]]:
    """Per route: the most answers within every variant's budgets (dev only).

    Ties break towards the stricter (higher) thresholds, so an unconstrained
    route does not drift to answering everything.
    """
    gated = [r for r in records if r.variant in GATED_VARIANTS]
    chosen: dict[str, Thresholds] = {}
    report: dict[str, Any] = {}
    for route in ("policy_faq", "product"):
        by_variant = [
            rows
            for v in GATED_VARIANTS
            if (rows := [r for r in gated if r.route == route and r.variant == v])
        ]
        if not by_variant:
            report[route] = {"feasible": False, "reason": "no dev records"}
            continue
        best: tuple[Any, ...] | None = None
        for dense_answer, lexical in itertools.product(DENSE_GRID, LEXICAL_GRID):
            for dense_clarify in (d for d in DENSE_GRID if d <= dense_answer):
                candidate = Thresholds(
                    dense_answer=dense_answer,
                    dense_clarify=dense_clarify,
                    dense_floor=dense_clarify,
                    lexical_answer=lexical,
                    lexical_clarify=min(1.0, lexical + 0.5),
                )
                answer, off, hard, abstain = _worst_variant(by_variant, candidate)
                if (
                    off > OFF_TOPIC_MAX + EPS
                    or hard > GATES["hard_negative_wrong_max"] + EPS
                    or abstain > GATES["false_abstain_max"] + EPS
                ):
                    continue
                rank = (answer, -abstain, dense_answer, dense_clarify, lexical)
                if best is None or rank > best[0]:
                    best = (rank, candidate, (answer, off, hard, abstain))
        if best is None:
            report[route] = {"feasible": False}
            continue
        chosen[route] = best[1]
        answer, off, hard, abstain = best[2]
        report[route] = {
            "feasible": True,
            "thresholds": asdict(best[1]),
            "dev": {
                "answer_rate": round(answer, 4),
                "off_topic_wrong": round(off, 4),
                "hard_negative_wrong": round(hard, 4),
                "false_abstain": round(abstain, 4),
            },
        }
    if "policy_faq" in chosen:
        # lookup_policy searches a subset of the same corpus with the same signals.
        chosen["policy"] = chosen["policy_faq"]
    return chosen, report
