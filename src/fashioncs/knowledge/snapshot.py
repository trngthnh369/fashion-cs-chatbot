"""Immutable policy snapshots: the revisions in force on one Vietnam-local date.

This is the Phase 2 core of Phase 3's ``PolicySnapshot``: tools read params and
clauses from a snapshot, never from "the latest" revision, so every policy fact
carries the ``snapshot_id`` it came from.

``snapshot_id`` is derived from the content of the revisions in force, not from the
date: two dates covered by the same revisions share one snapshot id.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date

from fashioncs.knowledge.sources import (
    Clause,
    KnowledgeBase,
    ParamValue,
    PolicyRevision,
)

SNAPSHOT_PREFIX = "ps-"
SNAPSHOT_HASH_CHARS = 16
GENERAL_SUBJECT = "general"
ORDER_SUBJECT_PREFIX = "order:"


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    snapshot_id: str
    as_of: date
    revisions: tuple[PolicyRevision, ...]  # one per document, sorted by doc_id
    effective_from: date
    effective_to: date | None  # half-open, like the revisions

    def revision(self, doc_id: str) -> PolicyRevision:
        for revision in self.revisions:
            if revision.doc_id == doc_id:
                return revision
        raise LookupError(f"{self.snapshot_id}: no revision of {doc_id}")

    def params(self, doc_id: str) -> Mapping[str, ParamValue]:
        """Params of one document: names like ``window_start`` recur across docs."""
        return self.revision(doc_id).params

    def clauses(self) -> Iterator[tuple[PolicyRevision, Clause]]:
        for revision in self.revisions:
            for clause in revision.clauses:
                yield revision, clause

    def clause(self, clause_id: str) -> tuple[PolicyRevision, Clause] | None:
        return next(
            ((r, c) for r, c in self.clauses() if c.clause_id == clause_id), None
        )


def snapshot_at(knowledge: KnowledgeBase, day: date) -> PolicySnapshot:
    """The snapshot of every policy document in force on ``day``."""
    doc_ids = sorted({r.doc_id for r in knowledge.policies})
    revisions = tuple(knowledge.revision_at(doc_id, day) for doc_id in doc_ids)
    digest = hashlib.sha256()
    for revision in revisions:
        digest.update(revision.model_dump_json().encode("utf-8"))
        digest.update(b"\x1e")
    ends = [r.effective_to for r in revisions if r.effective_to is not None]
    return PolicySnapshot(
        snapshot_id=SNAPSHOT_PREFIX + digest.hexdigest()[:SNAPSHOT_HASH_CHARS],
        as_of=day,
        revisions=revisions,
        effective_from=max(r.effective_from for r in revisions),
        effective_to=min(ends) if ends else None,
    )


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """The policy subject a tool call serves and the snapshot it must read."""

    subject: str
    snapshot: PolicySnapshot

    @property
    def snapshot_id(self) -> str:
        return self.snapshot.snapshot_id

    @property
    def as_of(self) -> date:
        return self.snapshot.as_of

    @classmethod
    def general(cls, knowledge: KnowledgeBase, day: date) -> PolicyContext:
        return cls(GENERAL_SUBJECT, snapshot_at(knowledge, day))

    @classmethod
    def for_order(
        cls, knowledge: KnowledgeBase, order_id: str, placed_day: date
    ) -> PolicyContext:
        """An order subject reads the revisions in force on its placement date."""
        return cls(ORDER_SUBJECT_PREFIX + order_id, snapshot_at(knowledge, placed_day))
