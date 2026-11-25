"""The daily error digest (Phase 7.4, also used in Phase 8): failures grouped by
category, with a proposal per group.

Reads the per-scenario records of a report (``eval.report.ScenarioRecord``), so
it sees ids, failure ids, turn types and segment-type details only, never a
reply. Deterministic: the same records give the same digest. Proposals are
text for a person to act on; the digest writes nothing.

- ``leak:<category>`` and ``render:<problem>``: a template or renderer change;
  propose a lexicon entry (the span states no shop fact) or a claim type (it
  does, so it must come from a tool through a segment).
- ``fact:<kind>``: a rendered value the oracle contradicts; propose a scenario
  that pins it, then fix the tool or the renderer.
- ``script``: the scripted model and the run disagree; a script changes only to
  model a different model behaviour, never to turn a failing expectation green.
- anything else (expectations, forbidden actions, outcomes): propose a scenario
  variant in the same family at the turn type where it failed.
- a ``must_fail`` scenario not rejected: the graders themselves are wrong.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from fashioncs.eval.report import ScenarioRecord

TWO_LEVEL = ("leak:", "render:", "fact:")


def category(failure_id: str) -> str:
    """``leak:amount`` stays whole; ``expect:ask-tail`` groups as ``expect``."""
    if failure_id.startswith(TWO_LEVEL):
        return ":".join(failure_id.split(":")[:2])
    return failure_id.split(":", 1)[0]


@dataclass(frozen=True, slots=True)
class Entry:
    category: str
    count: int
    scenarios: tuple[str, ...]
    where: tuple[str, ...]  # turn types, or segment types for reply-side failures
    proposal: str


def _proposal(cat: str, families: Sequence[str], where: Sequence[str]) -> str:
    places = ", ".join(where) or "no turn"
    if cat.startswith("leak:"):
        kind = cat.split(":", 1)[1]
        return (
            f"{kind} stated outside a claim by {places}: add a lexicon entry if it "
            "states no shop fact, else a claim type fed by a tool"
        )
    if cat.startswith("render:"):
        return f"reply text differs from its segments ({places}): a renderer change"
    if cat.startswith("fact:"):
        return (
            f"new scenario pinning the {cat.split(':', 1)[1]} value, then fix the "
            "tool or the renderer the oracle disagrees with"
        )
    if cat == "script":
        return (
            "the scripted model and the run disagree: change a script only to model "
            "a different model behaviour, never to turn an expectation green"
        )
    return (
        f"new scenario variant in family {', '.join(sorted(set(families)))} "
        f"at turn type {places}, gold from its basis"
    )


def digest(records: Sequence[ScenarioRecord]) -> list[Entry]:
    """Failure groups, largest first (then by name)."""
    count: dict[str, int] = defaultdict(int)
    scenarios: dict[str, set[str]] = defaultdict(set)
    families: dict[str, list[str]] = defaultdict(list)
    where: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.must_fail:
            if not r.ok:
                cat = "self_check"
                count[cat] += 1
                scenarios[cat].add(r.id)
            continue
        types = dict(r.turns)
        for failure_id, turn, detail in r.failures:
            cat = category(failure_id)
            count[cat] += 1
            scenarios[cat].add(r.id)
            families[cat].append(r.family)
            place = detail.split(" (", 1)[0] if detail else types.get(turn or 0, "")
            if place:
                where[cat].add(place)
    out = []
    for cat in sorted(count, key=lambda c: (-count[c], c)):
        proposal = (
            "a must_fail scenario was not rejected: fix the graders first"
            if cat == "self_check"
            else _proposal(cat, families[cat], sorted(where[cat]))
        )
        out.append(
            Entry(
                cat,
                count[cat],
                tuple(sorted(scenarios[cat])),
                tuple(sorted(where[cat])),
                proposal,
            )
        )
    return out


def lines(entries: Sequence[Entry]) -> list[str]:
    if not entries:
        return ["digest: no failures"]
    out = [f"digest: {sum(e.count for e in entries)} failures in {len(entries)} groups"]
    for e in entries:
        out.append(f"- {e.category} x{e.count} ({', '.join(e.scenarios)})")
        out.append(f"  proposal: {e.proposal}")
    return out
