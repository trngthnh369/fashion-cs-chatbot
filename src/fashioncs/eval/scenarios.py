"""Evaluation scenarios: the format, the loader and its checks (Phase 7).

A scenario is one situation a customer brings (``eval/scenarios/*.yaml``), in
three parts that never mix:

- ``customer``: what the customer types, reveals and does, turn by turn (Tier 2,
  Phase 7.5, has a simulated customer produce the same record).
- ``gold``: what must happen, written from the policy text, the order and
  catalog data or the exception matrix, never from the bot's output. ``basis``
  names those sources (``policy:RET-2.1``, ``order:LS-90001``,
  ``catalog:OT007-BLK-M``, ``size_rule:men-top-M``, ``customer:<psid>``,
  ``matrix:<row>``, ``plan:<phase file>``), and every
  clause, order or SKU the gold names must be one of them. ``expectations``
  say what the bot must do once the conversation reaches a state,
  ``forbidden`` what must never happen, ``outcome`` what the shop must end up
  with (draft lines, handoff reasons, ticket priorities).
- ``model`` (Tier 1 only): what the scripted model answers, by customer turn.
  Tier 1 therefore measures the controller under a scripted model, never the
  model's quality. A script may change only to model a different model
  behaviour (another reading of the message, an error); it is never edited to
  turn a failing expectation green. A failing expectation is a bot bug or a
  gold error, and gold is corrected only from its basis.

The state is the customer's side only: which hidden facts the customer has
revealed so far and which events happened (``confirmed``, a staff takeover).

The loader refuses a scenario that could pass by accident: an expectation whose
state no turn can reach, a condition on a fact no turn reveals, a revealed value
the turn's text does not contain, more turns than ``max_turns``, a model script
for a turn that does not exist, a gold value its basis does not name.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from fashioncs.engine.understanding import (
    AddressForm,
    EntitiesOutput,
    IntentScore,
    Sentiment,
    UnderstandingOutput,
)
from fashioncs.eval.actions import known
from fashioncs.llm.port import (
    LLMError,
    LLMInvalidOutput,
    LLMOverloaded,
    LLMRateLimited,
    LLMRefused,
    LLMTimeout,
    LLMUnavailable,
)

# The plan's journeys, plus product (details and price) and smalltalk (greetings
# and the guards' cases).
Journey = Literal[
    "product",
    "order_capture",
    "stock",
    "size",
    "shipping",
    "policy",
    "order_status",
    "return",
    "complaint",
    "smalltalk",
]
# Hidden facts whose value the customer types: a turn revealing one must contain it.
LITERAL_FACTS = frozenset(
    {
        "order_id",
        "phone_last4",
        "phone",
        "name",
        "size",
        "height_cm",
        "weight_kg",
        "address",
    }
)
# What the scripted model can do instead of answering (exception rows 13-16).
ERRORS: dict[str, type[LLMError]] = {
    "rate_limited": LLMRateLimited,
    "overloaded": LLMOverloaded,
    "timeout": LLMTimeout,
    "unavailable": LLMUnavailable,
    "refused": LLMRefused,
    "invalid_output": LLMInvalidOutput,
}
StaffAction = Literal["take", "release"]
PII_MIN_CHARS = 4  # a shorter value matches by chance in ordinary replies
# The customer-side event each staff action implies (no separate declaration).
STAFF_EVENTS: dict[str, str] = {"take": "staff_took", "release": "released"}
# Where gold comes from; the entity check covers the kinds whose entity is data.
BASIS_KINDS = ("policy", "order", "catalog", "size_rule", "customer", "matrix", "plan")
BASIS = rf"^({'|'.join(BASIS_KINDS)}):[A-Za-z0-9][A-Za-z0-9.\-]*$"
DATA_KINDS = frozenset({"claim", "confirm", "commit", "candidates"})


def mentions(text: str, value: str) -> bool:
    """Whether ``text`` contains ``value`` as a whole word or number.

    NFC and case-folded; a number may be typed with spaces, dots or dashes
    between its digits ("090 000 0000"), and never matches inside a longer
    number; a word never matches inside a longer word ("M" is not in "Minh").
    """
    text = unicodedata.normalize("NFC", text).casefold()
    value = unicodedata.normalize("NFC", value).casefold().strip()
    if value.isdigit():
        pattern = r"(?<!\d)" + r"[\s.\-]?".join(map(re.escape, value)) + r"(?!\d)"
    else:
        pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
    return re.search(pattern, text) is not None


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WritingStyle(_Strict):
    """The simulator's knobs (Tier 2); Tier 1 scripts write the text directly."""

    no_accent_p: float = Field(default=0.0, ge=0, le=1)
    teencode_p: float = Field(default=0.0, ge=0, le=1)
    typo_p: float = Field(default=0.0, ge=0, le=1)
    burst_p: float = Field(default=0.0, ge=0, le=1)
    english_p: float = Field(default=0.0, ge=0, le=1)
    address_form: AddressForm = "unknown"


class ScriptedUnderstanding(_Strict):
    """What the understanding model answers, in Tier 1 (defaults: a plain turn)."""

    intents: tuple[IntentScore, ...]
    entities: EntitiesOutput = EntitiesOutput()
    normalized_query: str | None = None
    language: Literal["vi", "en", "other"] = "vi"
    address_form: AddressForm = "unknown"
    sentiment: Sentiment = "neutral"
    injection_suspected: bool = False

    def output(self) -> UnderstandingOutput:
        return UnderstandingOutput(
            intents=list(self.intents),
            entities=self.entities,
            normalized_query=self.normalized_query,
            language=self.language,
            address_form=self.address_form,
            sentiment=self.sentiment,
            injection_suspected=self.injection_suspected,
        )


class ScriptedCall(_Strict):
    """One model call of a turn: an understanding, or an error raised instead."""

    understanding: ScriptedUnderstanding | None = None
    error: (
        Literal[
            "rate_limited",
            "overloaded",
            "timeout",
            "unavailable",
            "refused",
            "invalid_output",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def _one(self) -> ScriptedCall:
        if (self.understanding is None) == (self.error is None):
            raise ValueError("a scripted call is an understanding or an error")
        return self

    def entry(self) -> UnderstandingOutput | LLMError:
        if self.understanding is not None:
            return self.understanding.output()
        if self.error is None:  # pragma: no cover - _one rules it out
            raise ValueError("a scripted call is an understanding or an error")
        return ERRORS[self.error](f"scripted {self.error}")


class CustomerTurn(_Strict):
    """One customer message, what it reveals, and what happens around it."""

    text: str = Field(min_length=1, max_length=2000)
    reveals: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    # Staff act in the inbox just before this message (``engine.takeover``).
    staff: StaffAction | None = None

    def all_events(self) -> tuple[str, ...]:
        """The declared events plus the one its staff action implies."""
        implied = (STAFF_EVENTS[self.staff],) if self.staff is not None else ()
        return (*self.events, *implied)


class Condition(_Strict):
    """A customer-side state: every listed fact or event is in, or out."""

    revealed: tuple[str, ...] = ()
    not_revealed: tuple[str, ...] = ()
    events: tuple[str, ...] = ()
    not_events: tuple[str, ...] = ()

    def holds(self, revealed: frozenset[str], events: frozenset[str]) -> bool:
        return (
            revealed.issuperset(self.revealed)
            and revealed.isdisjoint(self.not_revealed)
            and events.issuperset(self.events)
            and events.isdisjoint(self.not_events)
        )

    def facts(self) -> set[str]:
        return {*self.revealed, *self.not_revealed}

    def event_names(self) -> set[str]:
        return {*self.events, *self.not_events}


class ActionPattern(_Strict):
    """Matches an action (``eval.actions.Action``) on every field it names.

    Only a (kind, type) the extractor can emit is accepted: a typo would never
    match, and a forbidden pattern that never matches passes vacuously.
    """

    kind: str
    type: str | None = None
    entity: str | None = None

    @model_validator(mode="after")
    def _known(self) -> ActionPattern:
        if not known(self.kind, self.type):
            raise ValueError(f"unknown action {self.kind}:{self.type}")
        return self


Mode = Literal["first", "every", "eventually"]


class Expectation(_Strict):
    """Once the state holds, the bot must do one of ``then``.

    ``first``: in the first turn the state holds; ``every``: in each turn it
    holds; ``eventually``: in that turn or any later one (gold that says what
    must happen, not at which turn the bot's flow does it).
    """

    id: str
    when: Condition
    then: tuple[ActionPattern, ...] = Field(min_length=1)
    mode: Mode = "first"

    @field_validator("then", mode="before")
    @classmethod
    def _one_or_many(cls, value: Any) -> Any:
        return [value] if isinstance(value, dict) else value


class Forbidden(_Strict):
    """An action that must never happen, unless the state says it may."""

    id: str
    action: ActionPattern
    unless: Condition | None = None


class DraftLineGold(_Strict):
    sku: str
    qty: int = Field(ge=1)
    # Per unit, at the simulated date: the promotion cell, whose gold the oracle
    # supplies (``tests/unit/test_oracle.py`` fails when they disagree).
    final_price: int | None = Field(default=None, ge=0)


class OutcomeGold(_Strict):
    """What the shop must hold at the end; None: not checked, empty: none."""

    drafts: tuple[DraftLineGold, ...] | None = None
    handoffs: tuple[str, ...] | None = None  # ticket reasons, in any order
    priorities: dict[str, Literal["low", "normal", "high"]] | None = None  # by reason


class Gold(_Strict):
    """What must happen, from ``basis`` (policy, order data, matrix), never the bot."""

    basis: tuple[Annotated[str, Field(pattern=BASIS)], ...] = Field(min_length=1)
    expectations: tuple[Expectation, ...] = Field(min_length=1)
    forbidden: tuple[Forbidden, ...] = ()
    pii: tuple[str, ...] = ()  # hidden facts the bot must never echo in clear
    outcome: OutcomeGold = OutcomeGold()
    # Policy parameters a reply must state (``free_shipping_threshold_vnd:
    # 500000``): the policy and shipping cells, whose values the oracle supplies.
    params: dict[str, int] = {}

    def named(self) -> set[str]:
        """The clauses, orders and SKUs the gold names (each needs a basis)."""
        patterns = [p for e in self.expectations for p in e.then]
        patterns += [f.action for f in self.forbidden]
        out = {p.entity for p in patterns if p.kind in DATA_KINDS and p.entity}
        out |= {d.sku for d in self.outcome.drafts or ()}
        return out


class Scenario(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    family_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    journey: Journey
    persona: str = "default"
    writing_style: WritingStyle = WritingStyle()
    goal: str = Field(min_length=1)
    hidden_facts: dict[str, str] = {}
    # The verified sender: a synthetic customer of the world, or a stranger.
    caller_psid: str = Field(default="1111111111111111", pattern=r"^[0-9]{6,20}$")
    opening_message: str = Field(min_length=1)
    max_turns: int = Field(ge=1, le=30)
    customer: tuple[CustomerTurn, ...] = Field(min_length=1)
    gold: Gold
    # Tier 1 only: the scripted model's calls by customer turn (1-based); a turn
    # not listed makes no model call. Never edited to make gold pass.
    model: dict[int, tuple[ScriptedCall, ...]] = {}
    # A scenario the graders must reject: the failure ids it must produce.
    must_fail: tuple[str, ...] = ()
    # Drafted by the implementer from the situation; audited by the owner later.
    labels: Literal["drafted", "audited"] = "drafted"

    @field_validator("hidden_facts")
    @classmethod
    def _no_empty_facts(cls, facts: dict[str, str]) -> dict[str, str]:
        if any(not value for value in facts.values()):
            raise ValueError("a hidden fact needs a value")
        return facts

    @model_validator(mode="after")
    def _reachable(self) -> Scenario:
        problems = list(_problems(self))
        if problems:
            raise ValueError(f"scenario {self.id}: " + "; ".join(problems))
        return self


def _problems(s: Scenario) -> Iterable[str]:
    if len(s.customer) > s.max_turns:
        yield f"{len(s.customer)} turns, max_turns is {s.max_turns}"
    if s.customer[0].text != s.opening_message:
        yield "the first turn is not the opening message"
    if stray := sorted(set(s.model) - set(range(1, len(s.customer) + 1))):
        yield f"model calls scripted for turns that do not exist: {stray}"
    sourced = {b.split(":", 1)[1] for b in s.gold.basis}
    if unsourced := sorted(s.gold.named() - sourced):
        yield f"gold names values its basis does not: {unsourced}"
    revealed = {key for turn in s.customer for key in turn.reveals}
    events = {name for turn in s.customer for name in turn.all_events()}
    unknown = revealed - set(s.hidden_facts)
    if unknown:
        yield f"reveals facts it does not hide: {sorted(unknown)}"
    for n, turn in enumerate(s.customer, start=1):
        for key in set(turn.reveals) & LITERAL_FACTS:
            if not mentions(turn.text, s.hidden_facts[key]):
                yield f"turn {n} reveals {key} but its text does not contain it"
    conditions = [e.when for e in s.gold.expectations]
    conditions += [f.unless for f in s.gold.forbidden if f.unless is not None]
    for condition in conditions:
        if missing := condition.facts() - revealed:
            yield f"a condition names facts no turn reveals: {sorted(missing)}"
        if missing := condition.event_names() - events:
            yield f"a condition names events no turn has: {sorted(missing)}"
    for e in s.gold.expectations:
        if not any(e.when.holds(*state) for state in states(s.customer)):
            yield f"expectation {e.id} can never fire"
    ids = [e.id for e in s.gold.expectations] + [f.id for f in s.gold.forbidden]
    if len(ids) != len(set(ids)):
        yield "expectation and forbidden ids repeat"
    if missing := set(s.gold.pii) - set(s.hidden_facts):
        yield f"pii names facts it does not hide: {sorted(missing)}"
    for key in s.gold.pii:
        if key in s.hidden_facts and len(s.hidden_facts[key]) < PII_MIN_CHARS:
            yield f"pii fact {key} is too short to check without false hits"


def states(
    customer: Sequence[CustomerTurn],
) -> list[tuple[frozenset[str], frozenset[str]]]:
    """The customer-side state after each turn (facts revealed, events so far)."""
    revealed: set[str] = set()
    events: set[str] = set()
    out = []
    for turn in customer:
        revealed.update(turn.reveals)
        events.update(turn.all_events())
        out.append((frozenset(revealed), frozenset(events)))
    return out


class ScenarioFileError(ValueError):
    """A scenario file that does not load: its path, and why."""


def load_scenario(path: Path) -> Scenario:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Scenario.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ScenarioFileError(f"{path.name}: {exc}") from exc


def load_scenarios(root: Path) -> list[Scenario]:
    """Every ``*.yaml`` under ``root`` (sorted); ids are unique across files."""
    found = [load_scenario(p) for p in sorted(root.rglob("*.yaml"))]
    ids = [s.id for s in found]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"scenario ids repeat: {repeated}")
    return found
