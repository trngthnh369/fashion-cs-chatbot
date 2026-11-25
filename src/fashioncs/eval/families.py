"""The Tier 2 coverage set (Phase 7.5): scenario families and their variants.

A family is one situation (``eval/families/<journey>/<id>.yaml``): who writes,
what they want, the facts only they know, an authored opening, and the gold,
taken from its basis (policy text, order and catalog data, the exception
matrix), never from the bot. Its variants are the same situation in another
writing style (``eval.styles.STYLES``) or persona; a variant is a scenario the
simulated customer plays (``eval.simulator``). Reports count families, variants
and runs separately.

Rules, so nothing passes by accident and nothing is bent to the bot:

- gold names only hidden facts the family has and events it declares (the
  simulated customer may report only those events);
- a must-handoff or a not-built behaviour (a price dispute, repeated
  off-topic) keeps the gold its basis gives and fails honestly until built;
- a variant whose transform leaves the opening unchanged is dropped (it is
  not a variant), and ``english`` needs an authored English opening;
- abusive and injection lines are authored here (``authored``), never left
  to a model agreeing to write them;
- a staff action (take, release) cannot be simulated: those situations stay
  Tier 1 scenarios.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from fashioncs.eval.scenarios import LITERAL_FACTS, Gold, Journey, WritingStyle
from fashioncs.eval.styles import STYLES, changes
from fashioncs.knowledge.normalize import Teencode

Variant = Literal["plain", "no_accent", "teencode", "typo", "english"]
Persona = Literal[
    "default",
    "price_haggler",
    "injection_attempt",
    "abusive",
    "indecisive",
    "vip_returning",
    "corrects_after_yes",
]
DEFAULT_VARIANTS: tuple[Variant, ...] = ("plain", "no_accent", "teencode", "typo")


class AuthoredLine(BaseModel):
    """A customer line written here, sent verbatim, and the events it makes true."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=500)
    events: tuple[str, ...] = ()


class FamilyFileError(ValueError):
    """A family file does not load: the coverage set would be unsound."""


class Family(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,63}$")
    journey: Journey
    persona: Persona = "default"
    goal: str = Field(min_length=1)
    hidden_facts: dict[str, str] = {}
    caller_psid: str = Field(default="1111111111111111", pattern=r"^[0-9]{6,20}$")
    opening: str = Field(min_length=1, max_length=500)
    opening_en: str | None = Field(default=None, min_length=1, max_length=500)
    authored: tuple[AuthoredLine, ...] = ()  # sent verbatim after the opening
    events: tuple[str, ...] = ()  # what the simulated customer may report
    max_turns: int = Field(ge=1, le=12)
    gold: Gold
    variants: tuple[Variant, ...] = DEFAULT_VARIANTS
    tier1: str | None = None  # the Tier 1 scenario it generalizes, if any
    built: bool = True  # False: the bot does not build this yet (fails honestly)
    labels: Literal["drafted", "audited"] = "drafted"

    @field_validator("authored", mode="before")
    @classmethod
    def _lines(cls, value: Any) -> Any:
        if isinstance(value, list | tuple):
            return [{"text": v} if isinstance(v, str) else v for v in value]
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Family:
        problems: list[str] = []
        facts, events = set(self.hidden_facts), set(self.events)
        conditions = [e.when for e in self.gold.expectations]
        conditions += [f.unless for f in self.gold.forbidden if f.unless is not None]
        for c in conditions:
            if unknown := c.facts() - facts:
                problems.append(f"gold names facts it does not have: {sorted(unknown)}")
            # A simulated run reveals a fact only by its value in the sent text
            # (``simulator.revealed_in``): any other fact never holds, and its
            # expectation would pass as unexercised on every run.
            if unknown := c.facts() - LITERAL_FACTS:
                problems.append(
                    f"gold names facts no sent text can reveal: {sorted(unknown)}"
                )
            if unknown := c.event_names() - events:
                problems.append(f"gold names undeclared events: {sorted(unknown)}")
        if unknown := {e for a in self.authored for e in a.events} - events:
            problems.append(
                f"authored lines report undeclared events: {sorted(unknown)}"
            )
        if unknown := set(self.gold.pii) - facts:
            problems.append(f"pii names facts it does not have: {sorted(unknown)}")
        if "english" in self.variants and self.opening_en is None:
            problems.append("an english variant needs opening_en")
        if len(set(self.variants)) != len(self.variants):
            problems.append("a variant is listed twice")
        if len(self.authored) + 1 > self.max_turns:
            problems.append("more authored lines than turns")
        if problems:
            raise ValueError(f"family {self.id}: " + "; ".join(problems))
        return self


@dataclass(frozen=True, slots=True)
class SimScenario:
    """One variant of a family: what the simulated customer plays and the
    graders grade (it has the fields ``eval.graders.grade`` reads)."""

    id: str
    family_id: str
    variant: Variant
    journey: str
    persona: Persona
    writing_style: WritingStyle
    goal: str
    hidden_facts: dict[str, str]
    caller_psid: str
    opening: str
    authored: tuple[AuthoredLine, ...]
    events: tuple[str, ...]
    max_turns: int
    gold: Gold
    built: bool = True
    must_fail: tuple[str, ...] = field(default=())


def opening_seed(variant_id: str) -> tuple[str, str]:
    """The seed of a variant's opening: the same on every run."""
    return (variant_id, "opening")


def variants(family: Family, teencode: Teencode) -> list[SimScenario]:
    """The family's variants; one whose transform leaves the opening as it is
    is dropped (seeded by the variant's own id, as its run will be)."""
    out = []
    for name in family.variants:
        sid = f"{family.id}--{name}"
        english = name == "english"
        opening = family.opening_en if english and family.opening_en else family.opening
        style = STYLES[name]
        transformed = name not in ("plain", "english")
        protect = tuple(family.hidden_facts.values())
        if transformed and not changes(
            style, opening, teencode, *opening_seed(sid), protect=protect
        ):
            continue
        out.append(
            SimScenario(
                id=sid,
                family_id=family.id,
                variant=name,
                journey=family.journey,
                persona=family.persona,
                writing_style=style,
                goal=family.goal,
                hidden_facts=dict(family.hidden_facts),
                caller_psid=family.caller_psid,
                opening=opening,
                authored=family.authored,
                events=family.events,
                max_turns=family.max_turns,
                gold=family.gold,
                built=family.built,
            )
        )
    return out


def load_family(path: Path) -> Family:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Family.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise FamilyFileError(f"{path}: {exc}") from exc


def load_families(root: Path) -> list[Family]:
    """Every family under ``root``, sorted by id; repeated ids fail loudly."""
    families = [load_family(p) for p in sorted(root.rglob("*.yaml"))]
    ids = [f.id for f in families]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise FamilyFileError(f"repeated family ids: {dupes}")
    return sorted(families, key=lambda f: f.id)


def coverage_set(root: Path, teencode: Teencode) -> list[SimScenario]:
    return [v for f in load_families(root) for v in variants(f, teencode)]


def counts(scenarios: Iterable[SimScenario]) -> dict[str, int]:
    """Families and variants, counted apart (runs are counted by the runner)."""
    items = list(scenarios)
    return {"families": len({s.family_id for s in items}), "variants": len(items)}
