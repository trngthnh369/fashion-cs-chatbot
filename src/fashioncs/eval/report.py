"""The evaluation report (Phase 7.4): ``eval/reports/tier1-<date>.md`` plus JSON.

Built from per-scenario records (``ScenarioRecord``: ids, failure ids, turn
types and counts only; never reply text or segments, which carry customer
data), the applicability measurement, the open known gaps and the value kinds
the oracle reached. Breakdowns by journey, writing style and turn type carry
95% intervals from the cluster bootstrap over families (``eval.metrics``,
fixed seed); a group with
fewer than ``MIN_FAMILIES`` families is marked indicative.

Tier 1 is "the controller under a scripted model", never a measure of model
quality (coordinator decision on s40); what only Tier 2 measures is listed as
not measured, never as passing. ``must_fail`` scenarios are grader
self-checks: listed apart and excluded from every rate.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from fashioncs.eval.applicability_eval import Measurement
from fashioncs.eval.known_gaps import KnownGap
from fashioncs.eval.labels import TIER1_LABEL
from fashioncs.eval.metrics import cluster_bootstrap
from fashioncs.eval.oracle.claims import VALUE_GAPS
from fashioncs.eval.scenario_run import ScenarioResult
from fashioncs.eval.scenarios import WritingStyle

SCHEMA = 1
MIN_FAMILIES = 40  # phase-07 Graders: fewer families is indicative only
# Failure ids that count as a correctness violation (zero tolerance in the gate).
CORRECTNESS_PREFIXES = ("fact:", "render:")
LEAK_PREFIX = "leak:"
WRONG_SKU_IDS = frozenset({"drafts", "draft_prices"})
# Why a failure detail may be kept: these name a segment type, never words.
DETAIL_PREFIXES = ("leak:", "render:")
# Measured only with a real model (Tier 2) or by the owner: never "passing" here.
NOT_MEASURED = (
    "p50 / p95 reply latency (HTTP path, frozen protocol)",
    "average cost per conversation",
    "judge tone score",
    "order capture, resolution and handoff rates with a real model",
    "clause selection and citation accuracy with a real model",
)
OWNER_CHECKLIST = (
    "plans/261119-k7q2-fashion-cs-chatbot/phase-07-eval.md, Owner checklist"
)


def style_bucket(style: WritingStyle) -> str:
    """The writing-style group: the knobs that are on, or ``plain``."""
    on = [
        name.removesuffix("_p")
        for name, value in style.model_dump().items()
        if name.endswith("_p") and value > 0
    ]
    return "+".join(on) or "plain"


@dataclass(frozen=True, slots=True)
class ScenarioRecord:
    """What the report keeps of one run: no reply text, no segment."""

    id: str
    family: str
    journey: str
    style: str
    must_fail: tuple[str, ...]
    failures: tuple[tuple[str, int | None, str], ...]  # (id, turn, safe detail)
    turns: tuple[tuple[int, str], ...]  # (n, turn type)
    checked: tuple[tuple[str, int], ...] = ()

    @classmethod
    def of(cls, result: ScenarioResult) -> ScenarioRecord:
        s = result.scenario
        return cls(
            id=s.id,
            family=s.family_id,
            journey=s.journey,
            style=style_bucket(s.writing_style),
            must_fail=tuple(sorted(s.must_fail)),
            failures=tuple(
                (f.id, f.turn, f.detail if f.id.startswith(DETAIL_PREFIXES) else "")
                for f in result.verdict.failures
            ),
            turns=tuple((t.n, t.turn_type) for t in result.turns),
            checked=result.checked,
        )

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ScenarioRecord:
        return cls(
            id=data["id"],
            family=data["family"],
            journey=data["journey"],
            style=data["style"],
            must_fail=tuple(data["must_fail"]),
            failures=tuple((f[0], f[1], f[2]) for f in data["failures"]),
            turns=tuple((t[0], t[1]) for t in data["turns"]),
            checked=tuple((c[0], c[1]) for c in data["checked"]),
        )

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(f[0] for f in self.failures)

    @property
    def ok(self) -> bool:
        """Graded right: no failure, or exactly its ``must_fail`` set."""
        return self.ids == set(self.must_fail)

    def turn_ok(self, n: int) -> bool:
        return not any(turn == n for _, turn, _ in self.failures)


@dataclass(frozen=True, slots=True)
class Group:
    name: str
    families: int
    count: int
    passed: int
    low: float
    high: float

    @property
    def rate(self) -> float:
        return self.passed / self.count if self.count else 0.0

    @property
    def indicative(self) -> bool:
        return self.families < MIN_FAMILIES


def _groups(
    outcomes: Iterable[tuple[str, str, bool]],  # (group, family, passed)
) -> list[Group]:
    """Pass rates per group, with ``eval.metrics.cluster_bootstrap`` over families."""
    values: dict[str, dict[str, float]] = defaultdict(dict)
    clusters: dict[str, dict[str, str]] = defaultdict(dict)
    for n, (group, family, passed) in enumerate(outcomes):
        values[group][str(n)] = float(passed)
        clusters[group][str(n)] = family
    out = []
    for name in sorted(values):
        ci = cluster_bootstrap(values[name], clusters[name])
        families = len(set(clusters[name].values()))
        n_passed = int(sum(values[name].values()))
        out.append(Group(name, families, ci.n, n_passed, ci.low, ci.high))
    return out


def by_scenario(
    records: Sequence[ScenarioRecord], key: Callable[[ScenarioRecord], str]
) -> list[Group]:
    return _groups((key(r), r.family, r.ok) for r in records)


def by_turn_type(records: Sequence[ScenarioRecord]) -> list[Group]:
    return _groups((t, r.family, r.turn_ok(n)) for r in records for n, t in r.turns)


def record_metrics(records: Sequence[ScenarioRecord]) -> dict[str, Any]:
    """The metrics that follow from the records alone: the report writes them,
    and the gate recomputes them from a report's records before trusting it."""
    graded = [r for r in records if not r.must_fail]

    def count(test: Callable[[str], bool]) -> int:
        return sum(1 for r in graded for f in r.failures if test(f[0]))

    return {
        "scenarios": len(graded),
        "families": len({r.family for r in graded}),
        "pass_rate": sum(r.ok for r in graded) / len(graded) if graded else 0.0,
        "journey_rates": {
            g.name: g.rate for g in by_scenario(graded, lambda r: r.journey)
        },
        "correctness_violations": count(lambda i: i.startswith(CORRECTNESS_PREFIXES)),
        "leaks": count(lambda i: i.startswith(LEAK_PREFIX)),
        "wrong_sku": count(lambda i: i in WRONG_SKU_IDS),
        "self_checks_ok": all(r.ok for r in records if r.must_fail),
    }


@dataclass(frozen=True, slots=True)
class Report:
    made: date
    revision: str  # git commit of the code measured
    plan_revision: str  # last commit touching the plan
    records: tuple[ScenarioRecord, ...]
    applicability: Measurement
    gaps: tuple[KnownGap, ...]
    value_kinds: tuple[str, ...]  # every kind of rendered value the oracle checks
    tier: str = "1"
    label: str = TIER1_LABEL
    notes: tuple[str, ...] = field(default=())

    @property
    def graded(self) -> tuple[ScenarioRecord, ...]:
        return tuple(r for r in self.records if not r.must_fail)

    @property
    def self_checks(self) -> tuple[ScenarioRecord, ...]:
        return tuple(r for r in self.records if r.must_fail)

    def metrics(self) -> dict[str, Any]:
        """What the Tier 3 gate compares (``eval.gate``)."""
        return {
            "tier": self.tier,
            **record_metrics(self.records),
            "applicability_accepted": len(self.applicability.accepted),
            "latency_p95_s": None,
            "cost_avg_usd": None,
        }

    def unreached(self) -> list[str]:
        seen = Counter[str]()
        for r in self.graded:
            seen.update(dict(r.checked))
        return [k for k in self.value_kinds if not seen[k]]

    def to_json(self) -> dict[str, Any]:
        m = self.applicability
        return {
            "schema": SCHEMA,
            "tier": self.tier,
            "label": self.label,
            "made": self.made.isoformat(),
            "revision": self.revision,
            "plan_revision": self.plan_revision,
            "metrics": self.metrics(),
            "not_measured": list(NOT_MEASURED),
            "open_known_gaps": [g.model_dump(mode="json") for g in self.gaps],
            "applicability": {
                "mutants": dict(m.mutants),
                "equivalent": dict(m.equivalent),
                "accepted": list(m.accepted),
                "goods": m.goods,
                "rejected_goods": list(m.rejected_goods),
                "typed_conditions": m.typed_conditions,
                "prose_conditions": m.prose_conditions,
                "lines": m.lines(),
            },
            "value_kinds_unreached": self.unreached(),
            "records": [r.to_json() for r in self.records],
            "notes": list(self.notes),
        }

    def markdown(self) -> str:
        m = self.metrics()
        out = [
            f"# Evaluation report, {self.made.isoformat()}",
            "",
            f"**{self.label}.**",
            f"Code {self.revision}, plan {self.plan_revision}.",
            "",
            "## Open known gaps",
            "",
        ]
        out += [
            f"- `{g.cell}`: recorded {g.recorded}, threshold {g.threshold}, "
            f"owner decision {g.decided.isoformat()} ({g.decision})"
            for g in self.gaps
        ] or ["- none"]
        out += [
            "",
            "## Summary",
            "",
            f"- Scenarios graded: {m['scenarios']} in {m['families']} families; "
            f"passed {sum(r.ok for r in self.graded)} ({m['pass_rate']:.1%}).",
            f"- Correctness violations (rendered values, reply fidelity): "
            f"{m['correctness_violations']}; fact-bearing spans outside their claim: "
            f"{m['leaks']}; wrong-SKU drafts: {m['wrong_sku']}.",
            f"- Grader self-checks (`must_fail`, outside every rate): "
            f"{sum(r.ok for r in self.self_checks)} of {len(self.self_checks)} "
            "rejected as expected.",
            f"- Every group has fewer than {MIN_FAMILIES} families, so every "
            "interval below is indicative only."
            if all(g.indicative for g in self._all_groups())
            else f"- Groups under {MIN_FAMILIES} families are marked indicative.",
            "",
        ]
        out += self._table("By journey", by_scenario(self.graded, lambda r: r.journey))
        styles = by_scenario(self.graded, lambda r: r.style)
        out += self._table("By writing style", styles)
        if len(styles) == 1:
            out += [
                f"One style only ({styles[0].name}): Tier 1 scripts write the text "
                "directly; the style transforms arrive with the simulator (7.5).",
                "",
            ]
        out += self._table("By turn type (turns)", by_turn_type(self.graded))
        out += [
            "## Applicability check",
            "",
            *(f"- {line}" for line in m_lines(self)),
            "",
        ]
        unreached = self.unreached()
        out += [
            "## Rendered values the oracle checked",
            "",
            "- Kinds never reached by a graded scenario: "
            + (", ".join(unreached) if unreached else "none"),
            *(f"  - {k}: {VALUE_GAPS.get(k, 'not named a gap')}" for k in unreached),
            "",
            "## Not measured in Tier 1",
            "",
            *(f"- {item}: not measured ({OWNER_CHECKLIST})" for item in NOT_MEASURED),
            "",
        ]
        failing = [r for r in self.graded if not r.ok]
        out += ["## Failing scenarios", ""]
        out += [f"- `{r.id}`: " + ", ".join(sorted(r.ids)) for r in failing] or [
            "- none"
        ]
        out += [""] + [f"- {n}" for n in self.notes]
        return "\n".join(out).rstrip() + "\n"

    def _all_groups(self) -> list[Group]:
        graded = self.graded
        return [
            *by_scenario(graded, lambda r: r.journey),
            *by_scenario(graded, lambda r: r.style),
            *by_turn_type(graded),
        ]

    @staticmethod
    def _table(title: str, groups: Sequence[Group]) -> list[str]:
        rows = [
            f"| {g.name} | {g.families} | {g.count} | {g.rate:.1%} | "
            f"{g.low:.1%} to {g.high:.1%} | {'indicative' if g.indicative else ''} |"
            for g in groups
        ]
        return [
            f"## {title}",
            "",
            "| Group | Families | Count | Pass rate | 95% interval | |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
        ]


def m_lines(report: Report) -> list[str]:
    return report.applicability.lines()


def dump(report: Report) -> str:
    return json.dumps(report.to_json(), ensure_ascii=False, indent=1) + "\n"
