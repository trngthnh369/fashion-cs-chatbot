"""The judge on a Tier 2 run (``eval local --judge``), and the export of Tier 2
transcripts for the owner's tone labels (``eval transcripts``).

The Tier 2 report never holds customer text, so the judge reads each
conversation in memory right after it runs. Its scores go to their own file
(``tier2-<date>-judge.json``), never into a record, a verdict, a rate or the
Tier 3 gate: a judge 1 on a passed conversation leaves it passed, a judge 5 on
a failed one leaves it failed. The plan's target (an average of at least 4 of
5, no family below 3) is shown next to the numbers, reported and never gated.
The judge runs only with a calibration result for the current judge (its
digest: prompt, schema and model) made on the full owner-labelled set.

The export writes the conversations of a Tier 2 run, simulated customers on
synthetic data, to one gitignored YAML file with an empty label column per
transcript, which the owner fills. It refuses any database but a
``*_eval_test`` one on this machine, read from the engine itself, so a real
conversation can never be exported.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Any

import yaml
from sqlalchemy.ext.asyncio import AsyncEngine

from fashioncs.demo import LOOPBACK_HOSTS
from fashioncs.eval.judge import (
    DIMENSIONS,
    Judged,
    Transcript,
    Turn,
    digest,
    judge,
    spend,
)
from fashioncs.eval.simulator import SimResult
from fashioncs.llm.port import LLMClient
from fashioncs.llm.pricing import PriceTable

TARGET_AVERAGE = 4  # phase-07 targets table, reported only
TARGET_FAMILY_FLOOR = 3
EXPORTABLE = re.compile(r"[a-z][a-z0-9_]*_eval_test")
_ID_UNSAFE = re.compile(r"[^a-z0-9._-]+")


class ExportRefused(ValueError):
    """Transcripts leave only a ``*_eval_test`` database on this machine."""


def transcript_of(result: SimResult) -> Transcript | None:
    """What the customer sent and what the shop replied, turn by turn
    (``None`` for a conversation with nothing in it)."""
    turns: list[Turn] = []
    for t in result.turns:
        if t.text:
            turns.append(Turn(role="customer", text=t.text))
        if t.reply:
            turns.append(Turn(role="shop", text=t.reply))
    if not turns:
        return None
    suffix = f".r{result.run}"
    base = _ID_UNSAFE.sub("-", result.scenario.id.lower()).strip("-._")
    base = base[: 64 - len(suffix)].rstrip("-._") or "conversation"
    return Transcript(
        id=f"{base}{suffix}", family_id=result.scenario.family_id, turns=tuple(turns)
    )


def refusal(result: Any, model: str) -> str | None:
    """Why the judge may not run on Tier 2 yet, from the calibration result
    (``None``: it may)."""
    if not isinstance(result, dict):
        return "no calibration result (eval judge-calibrate)"
    if result.get("status") != "ready":
        return f"the calibration is {result.get('status', 'unknown')}, not ready"
    if result.get("judge_digest") != digest(model):
        return "the calibration was made for another judge prompt or model"
    return None


@dataclass
class Tier2Judge:
    """Called after each Tier 2 conversation; returns what it spent, so the
    run's spend cap counts the judge too. An aborted run is not judged."""

    llm: LLMClient
    prices: PriceTable
    model: str
    judged: list[Judged] = field(default_factory=list)

    async def __call__(self, result: SimResult) -> Decimal:
        transcript = transcript_of(result)
        if result.aborted is not None or transcript is None:
            return Decimal(0)
        judged = await judge(self.llm, transcript)
        self.judged.append(judged)
        return spend(judged, self.prices, self.model)


def require_exportable(engine: AsyncEngine) -> None:
    """Refuse unless the engine points at a ``*_eval_test`` database on this
    machine (the Tier 2 database, never a serving one)."""
    url = engine.url
    if not EXPORTABLE.fullmatch(url.database or ""):
        raise ExportRefused(f"{url.database!r} is not a *_eval_test database")
    if url.host not in LOOPBACK_HOSTS:
        raise ExportRefused(f"database host {url.host!r} is not loopback")


@dataclass
class TranscriptCollector:
    """Keeps each conversation of a run in memory, for ``write_transcripts``.
    Built on the run's engine, it refuses before anything runs."""

    engine: AsyncEngine
    collected: list[Transcript] = field(default_factory=list)

    def __post_init__(self) -> None:
        require_exportable(self.engine)

    async def __call__(self, result: SimResult) -> Decimal:
        transcript = transcript_of(result)
        if result.aborted is None and transcript is not None:
            self.collected.append(transcript)
        return Decimal(0)


def write_transcripts(
    path: Path, transcripts: Sequence[Transcript], source: str
) -> None:
    """One YAML file, an empty label column per transcript; never overwrites
    (it may already hold the owner's labels)."""
    data = {
        "source": source,
        "how": (
            "label a transcript by setting labelled_by: owner and every label "
            "to an integer from 1 to 5 (src/fashioncs/llm/prompts/judge.md); "
            "leave the others empty"
        ),
        "transcripts": [
            {
                "id": t.id,
                "family_id": t.family_id,
                "labelled_by": None,
                "labels": dict.fromkeys(DIMENSIONS),
                "turns": [turn.model_dump() for turn in t.turns],
            }
            for t in transcripts
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False, width=100)


def _mean(values: Sequence[int]) -> float | None:
    return round(mean(values), 3) if values else None


def _lowest(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return min(present) if present else None


def _meets(average: float | None, lowest: float | None) -> bool:
    if average is None or lowest is None:
        return False
    return average >= TARGET_AVERAGE and lowest >= TARGET_FAMILY_FLOOR


def summary(judged: Sequence[Judged], model: str) -> dict[str, Any]:
    """Averages per dimension, overall and per family, and the plan's target
    beside them. No transcript text, no verdict."""
    scored = [(j, j.scores) for j in judged if j.scores is not None]
    families = sorted({j.family_id for j, _ in scored})
    overall = {d: _mean([s.of(d) for _, s in scored]) for d in DIMENSIONS}
    by_family = {
        f: {
            d: _mean([s.of(d) for j, s in scored if j.family_id == f])
            for d in DIMENSIONS
        }
        for f in families
    }
    floor = {d: _lowest([v[d] for v in by_family.values()]) for d in DIMENSIONS}
    met = bool(scored) and all(_meets(overall[d], floor[d]) for d in DIMENSIONS)
    return {
        "judge_digest": digest(model),
        "model": model,
        "role": "secondary grader: reported, never gated, never changes a verdict",
        "judged": len(scored),
        "excluded": {j.transcript_id: j.excluded for j in judged if j.excluded},
        "families": len(families),
        "average": overall,
        "family_minimum": floor,
        "by_family": by_family,
        "target": (
            f"average at least {TARGET_AVERAGE} of 5, no family below "
            f"{TARGET_FAMILY_FLOOR}, on every dimension (reported, not gated)"
        ),
        "target_met": met,
    }
