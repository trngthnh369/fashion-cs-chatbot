"""Parse the authored knowledge files under ``knowledge/`` into typed models.

Policy revisions (``knowledge/policy/<doc_id>/r<N>.md``) carry YAML front matter with
the revision's params and per-clause metadata (authored renderings, typed decision
rules); the Markdown body holds one ``## <CLAUSE-ID> <title>`` section per clause.
FAQ and guide files hold one ``## <ID> <title>`` section per entry, whose body is the
authored answer. Slots are written ``{{param:<name>}}``.

Parsing checks structure only; cross-file rules (date overlap, ``depends_on``
targets, slot resolution) live in ``fashioncs.data.validate``.
"""

from __future__ import annotations

import re
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

CLAUSE_ID = re.compile(r"^[A-Z]{2,5}-\d+(?:\.\d+)*$")
ENTRY_ID = re.compile(r"^(?:FAQ|SZG|CARE)-\d+(?:\.\d+)*$")
SECTION_HEADING = re.compile(r"^## (\S+) (.+?)\s*$", re.MULTILINE)
SLOT = re.compile(r"\{\{\s*([a-z]+):([a-z_][a-z0-9_]*)\s*\}\}")
# Anything that looks like a slot; text matching this but not ``SLOT`` is malformed.
SLOT_LIKE = re.compile(r"\{\{[^}]*\}\}")
REVISION_FILE = re.compile(r"^r(\d+)\.md$")
FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.DOTALL)

CRLF, LF = "\r\n", "\n"
ParamValue = int | bool | str
Text = Annotated[str, Field(min_length=1)]


class SourceError(ValueError):
    """A knowledge file is malformed."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ConditionSource(StrEnum):
    """Where a decision condition's value comes from at runtime."""

    FACT = "fact"  # a tool result (order dates, delivery status)
    ENTITY = "entity"  # something the customer stated
    ASK = "ask"  # must be asked when unknown


class Condition(_Frozen):
    name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$")
    source: ConditionSource


class Comparison(_Frozen):
    """``cond <op> (param | value)``; exactly one right-hand side."""

    cond: str
    op: Literal["eq", "ne", "lt", "le", "gt", "ge"]
    param: str | None = None
    value: ParamValue | None = None


class Outcome(_Frozen):
    result: Literal["eligible", "ineligible", "applies", "does_not_apply"]
    reason_code: str | None = None
    when: tuple[Comparison, ...]


class Decision(_Frozen):
    """Typed rule for a decision-bearing clause (windows, exclusions, fees).

    Outcomes are evaluated in order and the first whose comparisons all hold wins
    (``first_match``): an earlier outcome may rely on a later one never being
    reached, e.g. ``not_delivered`` is checked before the window.
    """

    conditions: tuple[Condition, ...] = Field(min_length=1)
    outcomes: tuple[Outcome, ...] = Field(min_length=1)
    evaluation: Literal["first_match"] = "first_match"
    conditional_vi: Text
    conditional_en: Text


class ClauseMeta(_Frozen):
    render_vi: Text
    render_en: Text
    depends_on: tuple[str, ...] = ()
    decision: Decision | None = None


class Clause(_Frozen):
    clause_id: str
    title: str
    text: str
    render_vi: str
    render_en: str
    depends_on: tuple[str, ...]
    decision: Decision | None


class PolicyRevision(_Frozen):
    doc_id: str
    title: str
    revision: int = Field(ge=1)
    effective_from: date
    effective_to: date | None
    params: dict[str, ParamValue]
    clauses: tuple[Clause, ...]
    path: str

    def covers(self, day: date) -> bool:
        """Half-open ``[effective_from, effective_to)`` on Vietnam-local dates."""
        return self.effective_from <= day and (
            self.effective_to is None or day < self.effective_to
        )


class Entry(_Frozen):
    """One FAQ question or guide section with its authored answer."""

    entry_id: str
    title: str
    answer: str


class EntryDocument(_Frozen):
    doc_id: str
    title: str
    entries: tuple[Entry, ...]
    path: str


class KnowledgeBase(_Frozen):
    policies: tuple[PolicyRevision, ...]
    faq: EntryDocument
    size_guide: EntryDocument
    care_guide: EntryDocument

    def revisions(self, doc_id: str) -> tuple[PolicyRevision, ...]:
        """Revisions of one document, oldest first."""
        return tuple(
            sorted(
                (r for r in self.policies if r.doc_id == doc_id),
                key=lambda r: r.revision,
            )
        )

    def revision_at(self, doc_id: str, day: date) -> PolicyRevision:
        """The revision of ``doc_id`` in force on Vietnam-local ``day``."""
        matches = [r for r in self.revisions(doc_id) if r.covers(day)]
        if len(matches) != 1:
            raise LookupError(f"{doc_id}: {len(matches)} revisions cover {day}")
        return matches[0]

    def entry_documents(self) -> tuple[EntryDocument, ...]:
        return (self.faq, self.size_guide, self.care_guide)


def slots(text: str) -> list[tuple[str, str]]:
    """``(kind, name)`` for every ``{{kind:name}}`` slot in ``text``."""
    return SLOT.findall(text)


def _split(path: Path) -> tuple[dict[str, Any], str]:
    try:
        # Normalised so content hashes do not depend on the checkout's line endings.
        raw = path.read_text(encoding="utf-8").replace(CRLF, LF)
    except OSError as exc:
        raise SourceError(f"{path}: cannot read ({exc.strerror})") from exc
    match = FRONT_MATTER.match(raw)
    if match is None:
        raise SourceError(f"{path}: missing YAML front matter")
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise SourceError(f"{path}: front matter is not valid YAML: {exc}") from exc
    if not isinstance(meta, dict):
        raise SourceError(f"{path}: front matter is not a mapping")
    return meta, match.group(2)


def _sections(body: str, path: Path, id_pattern: re.Pattern[str]) -> list[Entry]:
    headings = list(SECTION_HEADING.finditer(body))
    sections: list[Entry] = []
    for index, heading in enumerate(headings):
        section_id, title = heading.group(1), heading.group(2)
        if not id_pattern.match(section_id):
            raise SourceError(f"{path}: bad section id {section_id!r}")
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        text = body[heading.end() : end].strip()
        if not text:
            raise SourceError(f"{path}: section {section_id} has no text")
        sections.append(Entry(entry_id=section_id, title=title, answer=text))
    ids = [s.entry_id for s in sections]
    if len(set(ids)) != len(ids):
        raise SourceError(f"{path}: duplicate section ids")
    return sections


def parse_policy_revision(path: Path, root: Path) -> PolicyRevision:
    """Parse one ``r<N>.md`` revision file."""
    meta, body = _split(path)
    file_match = REVISION_FILE.match(path.name)
    if file_match is None:
        raise SourceError(f"{path}: policy files are named r<N>.md")
    clause_meta = meta.pop("clauses", None)
    if not isinstance(clause_meta, dict):
        raise SourceError(f"{path}: front matter needs a clauses mapping")
    sections = _sections(body, path, CLAUSE_ID)
    body_ids = [s.entry_id for s in sections]
    if sorted(body_ids) != sorted(clause_meta):
        raise SourceError(
            f"{path}: clause ids differ between body {sorted(body_ids)} "
            f"and front matter {sorted(clause_meta)}"
        )
    try:
        clauses = tuple(
            Clause(
                clause_id=s.entry_id,
                title=s.title,
                text=s.answer,
                **ClauseMeta.model_validate(clause_meta[s.entry_id]).model_dump(),
            )
            for s in sections
        )
        revision = PolicyRevision(
            **meta,
            clauses=clauses,
            path=path.relative_to(root).as_posix(),
        )
    except (ValidationError, TypeError) as exc:
        raise SourceError(f"{path}: {exc}") from exc
    if revision.revision != int(file_match.group(1)):
        raise SourceError(f"{path}: revision {revision.revision} != file name")
    if path.parent.name != revision.doc_id:
        raise SourceError(f"{path}: doc_id {revision.doc_id} != directory name")
    return revision


def parse_entry_document(path: Path, root: Path) -> EntryDocument:
    """Parse the FAQ or a guide file."""
    meta, body = _split(path)
    try:
        return EntryDocument(
            doc_id=meta["doc_id"],
            title=meta["title"],
            entries=tuple(_sections(body, path, ENTRY_ID)),
            path=path.relative_to(root).as_posix(),
        )
    except (KeyError, ValidationError) as exc:
        raise SourceError(f"{path}: {exc}") from exc


def load_knowledge(root: Path) -> KnowledgeBase:
    """Load every authored source under ``root`` (the repo's ``knowledge/``)."""
    policy_dir = root / "policy"
    policies = tuple(
        parse_policy_revision(path, root) for path in sorted(policy_dir.glob("*/r*.md"))
    )
    if not policies:
        raise SourceError(f"{policy_dir}: no policy revisions found")
    return KnowledgeBase(
        policies=policies,
        faq=parse_entry_document(root / "faq.md", root),
        size_guide=parse_entry_document(root / "size_guide.md", root),
        care_guide=parse_entry_document(root / "care_guide.md", root),
    )
