"""The LLM judge (secondary grader) and its calibration against owner labels.

The judge scores only what the code graders cannot: how the shop talks (tone,
warmth, address_register) and whether its replies move the customer forward
(helpfulness, resolution, restraint in upselling). It never grades facts, and
its scores never change a code grader's verdict: they are reported in their own
section, outside every rate and outside the Tier 3 gate.

Calibration compares the judge with the owner's labels on the same transcripts
(``eval/judge/calibration/*.yaml``, at least ``REQUIRED`` of them). Tone labels
are the owner's alone: a file whose ``labelled_by`` is not ``owner`` does not
load, and no label is ever drafted by a model. Agreement is reported per
dimension (exact, within one point, mean absolute difference, quadratic
weighted kappa); no pass threshold is set, the plan asks for agreement to be
reported. The result is stamped with the judge's digest (prompt, output schema
and model), so a changed prompt or model needs a new calibration.
"""

from __future__ import annotations

import hashlib
import html
import json
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fashioncs.llm.port import (
    LLMClient,
    LLMError,
    LLMInvalidOutput,
    LLMRefused,
    LLMRequest,
    Message,
    Tier,
    Usage,
)
from fashioncs.llm.pricing import PriceTable, cost_usd

PROMPT_PATH = Path(__file__).resolve().parents[1] / "llm" / "prompts" / "judge.md"
DIMENSIONS = (
    "tone",
    "warmth",
    "address_register",
    "helpfulness",
    "resolution",
    "upsell",
)
SCALE = (1, 5)
REQUIRED = 30  # owner-labelled tone transcripts (phase-07, gold source 4)
JUDGE_TIER = Tier.STRONG
JUDGE_MAX_TOKENS = 400
JUDGE_TIMEOUT_S = 30.0
MAX_TURN_CHARS = 1200
MAX_TRANSCRIPT_CHARS = 16000
# The owner checklist's per-transcript figures (4,000 in, 400 out).
JUDGE_INPUT_TOKENS = 4000
# A calibration turn this long that also appears in the prompt is a leak.
LEAK_MIN_CHARS = 20

Status = Literal["missing", "insufficient", "ready"]
Role = Literal["customer", "shop"]


class JudgeScores(BaseModel):
    """The judge's structured answer: one integer score per dimension."""

    # strict: a label of true or "4" is a mistake, not a 1 or a 4.
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    tone: int = Field(ge=SCALE[0], le=SCALE[1])
    warmth: int = Field(ge=SCALE[0], le=SCALE[1])
    address_register: int = Field(ge=SCALE[0], le=SCALE[1])
    helpfulness: int = Field(ge=SCALE[0], le=SCALE[1])
    resolution: int = Field(ge=SCALE[0], le=SCALE[1])
    upsell: int = Field(ge=SCALE[0], le=SCALE[1])

    def of(self, dimension: str) -> int:
        return int(getattr(self, dimension))


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    text: str = Field(min_length=1)


class Transcript(BaseModel):
    """A finished conversation, as the judge reads it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    family_id: str = Field(min_length=1)
    turns: tuple[Turn, ...] = Field(min_length=1)


class LabelledTranscript(Transcript):
    """A calibration transcript: the owner's score on every dimension."""

    labels: JudgeScores


class ExportedTranscript(Transcript):
    """One entry of the export file (``eval transcripts``): unlabelled, or
    labelled by the owner on every dimension."""

    labelled_by: Literal["owner"] | None = None
    labels: dict[str, Any]


class ExportFile(BaseModel):
    """The file ``eval transcripts`` writes and the owner labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1)  # which run it came from
    how: str | None = None
    transcripts: tuple[ExportedTranscript, ...]


class CalibrationError(ValueError):
    """A calibration file is malformed, or the judge prompt contains one."""


@dataclass(frozen=True, slots=True)
class Calibration:
    transcripts: tuple[LabelledTranscript, ...]
    unlabelled: int = 0

    @property
    def status(self) -> Status:
        n = len(self.transcripts)
        if n == 0:
            return "missing"
        return "ready" if n >= REQUIRED else "insufficient"

    def line(self) -> str:
        return (
            f"{len(self.transcripts)} of {REQUIRED} owner-labelled tone "
            f"transcripts ({self.status}); {self.unlabelled} unlabelled"
        )


@cache
def system_prompt() -> str:
    """The rubric: the judge's cached prefix, no transcript in it."""
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def digest(model: str) -> str:
    """Identity of the judge: prompt, output schema and model."""
    payload = json.dumps(
        [system_prompt(), JudgeScores.model_json_schema(), model], sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def transcript_block(transcript: Transcript) -> str:
    """The conversation as inert data, each turn's role written by code. Past
    ``MAX_TRANSCRIPT_CHARS`` whole turns are dropped from the middle, never
    part of one: the opening (the address register) and the end (the
    resolution) stay."""
    turns = [
        f'<turn role="{t.role}">'
        f"{html.escape(t.text[:MAX_TURN_CHARS], quote=False)}</turn>"
        for t in transcript.turns
    ]
    first, rest = turns[0], turns[1:]
    budget = MAX_TRANSCRIPT_CHARS - len(first)
    tail: list[str] = []
    for turn in reversed(rest):
        if len(turn) + 1 > budget:
            break
        tail.append(turn)
        budget -= len(turn) + 1
    cut = len(rest) - len(tail)
    marker = [f'<cut turns="{cut}"/>'] if cut else []
    body = "\n".join([first, *marker, *reversed(tail)])
    return f"<transcript>\n{body}\n</transcript>"


def build_request(transcript: Transcript) -> LLMRequest:
    return LLMRequest(
        system=system_prompt(),
        messages=(Message("user", transcript_block(transcript)),),
        tier=JUDGE_TIER,
        effort="low",
        max_tokens=JUDGE_MAX_TOKENS,
        timeout_s=JUDGE_TIMEOUT_S,
    )


@dataclass(frozen=True, slots=True)
class Judged:
    """One transcript's judgement: scores, or why there are none."""

    transcript_id: str
    family_id: str
    scores: JudgeScores | None
    excluded: str | None  # refused, invalid_output, or the error type
    usage: Usage | None


async def judge(llm: LLMClient, transcript: Transcript) -> Judged:
    """Score one transcript; a refusal or a broken answer is counted apart,
    never as a score and never as a bot failure."""
    try:
        result = await llm.structured(build_request(transcript), JudgeScores)
    except LLMRefused:
        reason = "refused"
    except LLMInvalidOutput:
        reason = "invalid_output"
    except LLMError as exc:
        reason = type(exc).__name__
    else:
        return Judged(
            transcript.id, transcript.family_id, result.content, None, result.usage
        )
    return Judged(transcript.id, transcript.family_id, None, reason, None)


def spend(judged: Judged, prices: PriceTable, model: str) -> Decimal:
    """What one judge call cost. A call that returned no usage (refused,
    invalid, truncated, an error) is charged at the estimate: the model may
    have been billed, and the spend cap must not see it as free."""
    if judged.usage is not None:
        return cost_usd(judged.usage, prices)
    return estimate(1, prices, model)


def estimate(n: int, prices: PriceTable, model: str) -> Decimal:
    """``n`` transcripts at the checklist's per-transcript figures."""
    usage = Usage(
        input_tokens=JUDGE_INPUT_TOKENS,
        output_tokens=JUDGE_MAX_TOKENS,
        cache_read_tokens=0,
        cache_write_tokens=0,
        model=model,
        latency_ms=0,
    )
    return cost_usd(usage, prices) * n


# --- calibration -------------------------------------------------------------


def _labelled(entry: ExportedTranscript) -> LabelledTranscript | None:
    """The owner's labels, ``None`` for an untouched entry; anything in
    between (a label without ``labelled_by: owner``, or some labels left
    empty) fails loudly rather than counting as labelled or as not."""
    if set(entry.labels) != set(DIMENSIONS):
        names = ", ".join(DIMENSIONS)
        raise CalibrationError(f"{entry.id}: labels name exactly {names}")
    given = [v for v in entry.labels.values() if v is not None]
    if entry.labelled_by is None and not given:
        return None
    if entry.labelled_by != "owner" or len(given) != len(DIMENSIONS):
        raise CalibrationError(
            f"{entry.id}: partly labelled (labelled_by: owner and every label)"
        )
    try:
        scores = JudgeScores.model_validate(entry.labels)
    except ValidationError as exc:
        raise CalibrationError(f"{entry.id}: a label is not an integer 1 to 5") from exc
    return LabelledTranscript(
        id=entry.id, family_id=entry.family_id, turns=entry.turns, labels=scores
    )


def load_calibration(path: Path) -> Calibration:
    """The export file the owner labelled (``eval transcripts``); no file is
    no labels, and a malformed file fails loudly."""
    if not path.is_file():
        return Calibration(())
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        export = ExportFile.model_validate(data)
    except (yaml.YAMLError, ValidationError) as exc:
        raise CalibrationError(f"{path.name}: not an export of transcripts") from exc
    ids = [t.id for t in export.transcripts]
    if len(ids) != len(set(ids)):
        raise CalibrationError(f"{path.name}: two transcripts share an id")
    found = [_labelled(t) for t in export.transcripts]
    labelled = tuple(t for t in found if t is not None)
    calibration = Calibration(labelled, unlabelled=len(found) - len(labelled))
    check_independent(calibration, system_prompt())
    return calibration


def check_independent(calibration: Calibration, prompt: str) -> None:
    """The judge must not have seen the transcripts it is calibrated on."""
    for t in calibration.transcripts:
        for turn in t.turns:
            if len(turn.text) >= LEAK_MIN_CHARS and turn.text in prompt:
                raise CalibrationError(f"{t.id}: a calibration turn is in the prompt")


@dataclass(frozen=True, slots=True)
class Agreement:
    """Judge against owner on one dimension."""

    n: int
    exact: float | None
    within_one: float | None
    mean_abs_diff: float | None
    kappa: float | None  # quadratic weighted; None when undefined

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "exact": self.exact,
            "within_one": self.within_one,
            "mean_abs_diff": self.mean_abs_diff,
            "quadratic_weighted_kappa": self.kappa,
        }


def weighted_kappa(pairs: Sequence[tuple[int, int]]) -> float | None:
    """Cohen's kappa with quadratic weights on the 1-5 scale.

    ``None`` when undefined: no pairs, or no disagreement expected by chance
    (both raters gave one and the same score throughout).
    """
    if not pairs:
        return None
    lo, hi = SCALE
    k = hi - lo + 1
    n = len(pairs)
    observed = [[0.0] * k for _ in range(k)]
    for a, b in pairs:
        observed[a - lo][b - lo] += 1 / n
    rows = [sum(r) for r in observed]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    def w(i: int, j: int) -> float:
        return (i - j) ** 2 / (k - 1) ** 2

    seen = sum(w(i, j) * observed[i][j] for i in range(k) for j in range(k))
    chance = sum(w(i, j) * rows[i] * cols[j] for i in range(k) for j in range(k))
    if chance == 0:
        return None
    return 1 - seen / chance


def agreement(pairs: Sequence[tuple[int, int]]) -> Agreement:
    """``pairs`` of (owner, judge) scores on one dimension."""
    n = len(pairs)
    if n == 0:
        return Agreement(0, None, None, None, None)
    diffs = [abs(a - b) for a, b in pairs]
    return Agreement(
        n=n,
        exact=sum(d == 0 for d in diffs) / n,
        within_one=sum(d <= 1 for d in diffs) / n,
        mean_abs_diff=sum(diffs) / n,
        kappa=weighted_kappa(pairs),
    )


async def calibrate(
    llm: LLMClient, calibration: Calibration, model: str, prices: PriceTable
) -> dict[str, Any]:
    """Judge every calibration transcript and report agreement with the owner.
    The result never holds transcript text or the judge's raw answer; it is
    ``ready`` only when at least ``REQUIRED`` transcripts were scored."""
    by_id = {t.id: t for t in calibration.transcripts}
    judged = [await judge(llm, t) for t in calibration.transcripts]
    scored = [j for j in judged if j.scores is not None]
    per_dimension = {
        d: agreement(
            [
                (by_id[j.transcript_id].labels.of(d), j.scores.of(d))
                for j in scored
                if j.scores
            ]
        ).as_dict()
        for d in DIMENSIONS
    }
    spent = sum((spend(j, prices, model) for j in judged), Decimal(0))
    # Ready means the judge scored the full set: a judge that refused or broke
    # on the labels has not been calibrated, however many labels there are.
    ready = calibration.status == "ready" and len(scored) >= REQUIRED
    return {
        "judge_digest": digest(model),
        "model": model,
        "status": "ready" if ready else "incomplete",
        "labelled": len(calibration.transcripts),
        "required": REQUIRED,
        "scored": len(scored),
        "excluded": {j.transcript_id: j.excluded for j in judged if j.excluded},
        "agreement": per_dimension,
        "threshold": "none pre-registered: agreement is reported (phase-07 Graders)",
        "spent_usd": str(spent),
    }
