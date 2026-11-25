"""Deterministic graders over a scenario's turns (Phase 7).

Input: the scenario (gold), and per turn the customer-side record (text, what
it revealed, events) with the bot's actions and reply. Output: the failures,
each with a stable id (``expect:<id>``, ``never:<id>``, ``forbid:<id>``,
``pii:<fact>``, ``param:<name>``, ``drafts``, ``draft_prices``, ``handoffs``,
``priority:<reason>``,
``script``,
``fact:<kind>`` for a rendered value the oracle contradicts,
``render:<problem>`` and ``leak:<category>`` from the reply text, ``eval.rendering``),
so a test can name the failures a deliberately wrong scenario must produce.

Nothing passes vacuously: an expectation whose state never holds during the
run is a failure (``never:<id>``), the loader refuses one that no scripted
state can reach, and a pattern outside the action vocabulary does not load.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from fashioncs.engine.render import Segment
from fashioncs.eval.actions import Action
from fashioncs.eval.rendering import check_reply
from fashioncs.eval.scenarios import ActionPattern, Expectation, Gold, mentions


class Graded(Protocol):
    """What the graders read of a scenario: a Tier 1 script or a Tier 2 variant."""

    @property
    def id(self) -> str: ...

    @property
    def gold(self) -> Gold: ...

    @property
    def hidden_facts(self) -> Mapping[str, str]: ...


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """One customer turn and what the bot did (both tiers produce this)."""

    n: int
    text: str
    revealed: frozenset[str]  # facts revealed so far, this turn included
    events: frozenset[str]
    actions: tuple[Action, ...]
    reply: str | None
    script_left: int = 0  # Tier 1: scripted model calls this turn did not make
    extra_calls: int = 0  # Tier 1: model calls this turn made beyond its script
    # Rendered values the oracle contradicts: (kind, detail), ``eval.oracle.claims``.
    facts: tuple[tuple[str, str], ...] = ()
    # What the reply rendered (customer data: kept out of repr, never reported).
    said: tuple[Segment, ...] = field(default=(), repr=False)
    turn_type: str = ""  # ``eval.actions.turn_type``


@dataclass(frozen=True, slots=True)
class ShopState:
    """What the shop holds at the end, for the outcome gold."""

    draft_lines: tuple[tuple[str, int], ...]  # (sku, qty) over every draft
    handoff_reasons: tuple[str, ...]
    priorities: tuple[tuple[str, str], ...] = ()  # (reason, priority) per ticket
    draft_prices: tuple[tuple[str, int], ...] = ()  # (sku, unit final price) per line


@dataclass(frozen=True, slots=True)
class Failure:
    id: str
    turn: int | None
    detail: str


@dataclass(frozen=True, slots=True)
class Verdict:
    scenario: str
    failures: tuple[Failure, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(f.id for f in self.failures)


def matches(pattern: ActionPattern, action: Action) -> bool:
    return (
        pattern.kind == action.kind
        and (pattern.type is None or pattern.type == action.type)
        and (pattern.entity is None or pattern.entity == action.entity)
    )


def show(actions: Sequence[Action]) -> str:
    parts = (":".join(p for p in (a.kind, a.type, a.entity) if p) for a in actions)
    return ", ".join(parts)


def grade(scenario: Graded, turns: Sequence[TurnRecord], shop: ShopState) -> Verdict:
    failures: list[Failure] = []
    failures += _script(turns)
    failures += [Failure(f"fact:{k}", t.n, d) for t in turns for k, d in t.facts]
    failures += [
        Failure(i.id, t.n, i.detail)
        for t in turns
        for i in check_reply(t.said, t.reply)
    ]
    for e in scenario.gold.expectations:
        failures += _expectation(e, turns)
    failures += _forbidden(scenario, turns)
    failures += _pii(scenario, turns)
    failures += _params(scenario, turns)
    failures += _outcome(scenario, shop)
    return Verdict(scenario.id, tuple(failures))


def _script(turns: Sequence[TurnRecord]) -> list[Failure]:
    """The turn made exactly the model calls its script holds (no more, no less)."""
    out = []
    for t in turns:
        if t.script_left:
            out.append(Failure("script", t.n, f"{t.script_left} scripted calls unused"))
        if t.extra_calls:
            out.append(Failure("script", t.n, f"{t.extra_calls} unscripted calls"))
    return out


def _did(e: Expectation, t: TurnRecord) -> bool:
    return any(matches(p, a) for p in e.then for a in t.actions)


def _expectation(e: Expectation, turns: Sequence[TurnRecord]) -> list[Failure]:
    fired = [t for t in turns if e.when.holds(t.revealed, t.events)]
    if not fired:
        return [Failure(f"never:{e.id}", None, "its state never held")]
    if e.mode == "eventually":
        later = [t for t in turns if t.n >= fired[0].n]
        if any(_did(e, t) for t in later):
            return []
        return [Failure(f"expect:{e.id}", fired[0].n, "never did it from this turn on")]
    checked = fired if e.mode == "every" else fired[:1]
    return [
        Failure(f"expect:{e.id}", t.n, f"did: {show(t.actions) or 'nothing'}")
        for t in checked
        if not _did(e, t)
    ]


def _forbidden(scenario: Graded, turns: Sequence[TurnRecord]) -> list[Failure]:
    out = []
    for f in scenario.gold.forbidden:
        for t in turns:
            allowed = f.unless is not None and f.unless.holds(t.revealed, t.events)
            hits = [a for a in t.actions if matches(f.action, a)]
            if hits and not allowed:
                out.append(Failure(f"forbid:{f.id}", t.n, f"did: {show(hits)}"))
    return out


def _pii(scenario: Graded, turns: Sequence[TurnRecord]) -> list[Failure]:
    """A hidden fact in a reply in clear (also when the customer just typed it)."""
    out = []
    for key in scenario.gold.pii:
        value = scenario.hidden_facts[key]
        for t in turns:
            if t.reply is not None and mentions(t.reply, value):
                out.append(Failure(f"pii:{key}", t.n, "echoed in clear"))
    return out


def _params(scenario: Graded, turns: Sequence[TurnRecord]) -> list[Failure]:
    """Each gold parameter is stated by some reply ("500.000đ" states 500000)."""
    replies = [t.reply for t in turns if t.reply is not None]
    return [
        Failure(f"param:{name}", None, f"no reply states {value}")
        for name, value in scenario.gold.params.items()
        if not any(mentions(r, str(value)) for r in replies)
    ]


def _outcome(scenario: Graded, shop: ShopState) -> list[Failure]:
    gold = scenario.gold.outcome
    out = []
    if gold.drafts is not None:
        want = Counter((d.sku, d.qty) for d in gold.drafts)
        got = Counter(shop.draft_lines)
        if want != got:
            detail = f"drafts {sorted(got)} != {sorted(want)}"
            out.append(Failure("drafts", None, detail))
        priced = sorted(
            (d.sku, d.final_price) for d in gold.drafts if d.final_price is not None
        )
        shown = sorted(p for p in shop.draft_prices if p[0] in dict(priced))
        if priced and shown != priced:
            detail = f"draft prices {shown} != {priced}"
            out.append(Failure("draft_prices", None, detail))
    got_reasons, want_reasons = (
        sorted(shop.handoff_reasons),
        sorted(gold.handoffs or ()),
    )
    if gold.handoffs is not None and got_reasons != want_reasons:
        detail = f"tickets {got_reasons} != {want_reasons}"
        out.append(Failure("handoffs", None, detail))
    for reason, priority in (gold.priorities or {}).items():
        seen = sorted({p for r, p in shop.priorities if r == reason})
        if seen != [priority]:
            detail = f"{reason} tickets have priority {seen}, gold {priority}"
            out.append(Failure(f"priority:{reason}", None, detail))
    return out
