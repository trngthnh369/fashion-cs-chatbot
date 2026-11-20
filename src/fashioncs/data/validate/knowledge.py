"""Checks over the authored knowledge files: clauses, slots, decisions, revisions."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from itertools import pairwise
from typing import NamedTuple

from fashioncs.data.dataset import Dataset
from fashioncs.data.validate.issues import Issue
from fashioncs.knowledge.sources import (
    SLOT,
    SLOT_LIKE,
    Clause,
    Decision,
    KnowledgeBase,
    PolicyRevision,
    slots,
)

ORDERING_OPS = frozenset({"lt", "le", "gt", "ge"})
DIGIT = re.compile(r"\d")
BRACES = ("{{", "}}")
# Params with a fixed vocabulary: the runtime resolves them to a column.
ENUM_PARAMS = {"window_start": frozenset({"delivered_at", "placed_at"})}
DOC_PREFIX = {
    "returns": "RET",
    "exchange": "EXC",
    "warranty": "WAR",
    "shipping": "SHP",
    "payment": "PAY",
    "privacy": "PRV",
    "loyalty": "LOY",
}
EXPECTED_DOCS = frozenset(DOC_PREFIX)


def _clause_texts(clause: Clause) -> list[tuple[str, str]]:
    texts = [
        ("text", clause.text),
        ("render_vi", clause.render_vi),
        ("render_en", clause.render_en),
    ]
    if clause.decision is not None:
        texts += [
            ("conditional_vi", clause.decision.conditional_vi),
            ("conditional_en", clause.decision.conditional_en),
        ]
    return texts


def _without_slots(text: str) -> str:
    return SLOT_LIKE.sub("", text)


def _malformed_slots(text: str) -> list[str]:
    """Slot-like text the renderer would not substitute, so it would leak raw."""
    bad = [
        m.group(0) for m in SLOT_LIKE.finditer(text) if not SLOT.fullmatch(m.group(0))
    ]
    rest = _without_slots(text)
    return bad + [brace for brace in BRACES if brace in rest]


def _check_texts(
    revision: PolicyRevision, clause: Clause, where: str
) -> Iterator[Issue]:
    """Numbers live in front-matter params, reached only through slots."""
    for field_name, text in _clause_texts(clause):
        for kind, name in slots(text):
            if kind != "param":
                yield Issue(
                    "SLOT_KIND", where, f"{field_name}: unknown slot kind {kind}"
                )
            elif name not in revision.params:
                yield Issue("SLOT_UNRESOLVED", where, f"{field_name}: param {name}")
        for bad in _malformed_slots(text):
            yield Issue("SLOT_MALFORMED", where, f"{field_name}: {bad!r}")
        if DIGIT.search(_without_slots(text)):
            yield Issue(
                "LITERAL_NUMBER", where, f"{field_name}: numbers must be param slots"
            )


def _check_decision(
    revision: PolicyRevision, decision: Decision, where: str
) -> Iterator[Issue]:
    declared = {c.name for c in decision.conditions}
    for outcome in decision.outcomes:
        for comparison in outcome.when:
            if comparison.cond not in declared:
                yield Issue("DECISION_COND", where, f"undeclared {comparison.cond}")
            if (comparison.param is None) == (comparison.value is None):
                yield Issue("DECISION_RHS", where, "need exactly one of param/value")
            if comparison.param is None:
                continue
            value = revision.params.get(comparison.param)
            if value is None:
                yield Issue("DECISION_PARAM", where, f"param {comparison.param}")
            elif comparison.op in ORDERING_OPS and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                yield Issue("DECISION_PARAM", where, f"{comparison.param} not int")
        if outcome.result == "ineligible" and not outcome.reason_code:
            yield Issue("DECISION_REASON", where, "ineligible outcome needs reason")


def _check_revision(revision: PolicyRevision) -> Iterator[Issue]:
    for name, allowed in ENUM_PARAMS.items():
        value = revision.params.get(name)
        if value is not None and value not in allowed:
            yield Issue("PARAM_VALUE", revision.path, f"{name}={value!r}")
    prefix = DOC_PREFIX.get(revision.doc_id)
    seen: set[str] = set()
    for clause in revision.clauses:
        where = f"{revision.path}#{clause.clause_id}"
        if prefix is None or not clause.clause_id.startswith(f"{prefix}-"):
            yield Issue("CLAUSE_PREFIX", where, f"expected prefix {prefix}")
        if clause.clause_id in seen:
            yield Issue("CLAUSE_DUPLICATE", where, "clause id repeated")
        seen.add(clause.clause_id)
        yield from _check_texts(revision, clause, where)
        if clause.decision is not None:
            yield from _check_decision(revision, clause.decision, where)


def _check_revision_ranges(kb: KnowledgeBase, doc_id: str) -> Iterator[Issue]:
    """Revisions of one document tile time: no overlap, no gap, no empty range."""
    revisions = kb.revisions(doc_id)
    for earlier, later in pairwise(revisions):
        pair = f"r{earlier.revision}/r{later.revision}"
        if earlier.effective_to is None or earlier.effective_to > later.effective_from:
            yield Issue("REVISION_OVERLAP", doc_id, pair)
        elif earlier.effective_to < later.effective_from:
            yield Issue("REVISION_GAP", doc_id, pair)
    for revision in revisions:
        if (
            revision.effective_to is not None
            and revision.effective_to <= revision.effective_from
        ):
            yield Issue("REVISION_RANGE", revision.path, "empty effective range")


def check_knowledge(_dataset: Dataset, kb: KnowledgeBase) -> Iterator[Issue]:
    return knowledge_issues(kb)


def knowledge_issues(kb: KnowledgeBase) -> Iterator[Issue]:
    """Every knowledge rule; the indexer refuses to build when any is broken."""
    docs = {r.doc_id for r in kb.policies}
    for missing in sorted(EXPECTED_DOCS - docs):
        yield Issue("POLICY_MISSING", missing, "policy document missing")
    for revision in kb.policies:
        yield from _check_revision(revision)
    for doc_id in sorted(docs):
        yield from _check_revision_ranges(kb, doc_id)
    yield from _check_depends_on(kb)
    for document in kb.entry_documents():
        for entry in document.entries:
            where = f"{document.path}#{entry.entry_id}"
            if DIGIT.search(_without_slots(entry.answer)):
                yield Issue("LITERAL_NUMBER", where, "answers must not state numbers")
            if SLOT_LIKE.search(entry.answer) or any(b in entry.answer for b in BRACES):
                yield Issue("SLOT_KIND", where, "no slots here")


class _Node(NamedTuple):
    path: str
    clause_id: str


def _overlaps(a: PolicyRevision, b: PolicyRevision) -> bool:
    a_ends_after_b_starts = a.effective_to is None or a.effective_to > b.effective_from
    b_ends_after_a_starts = b.effective_to is None or b.effective_to > a.effective_from
    return a_ends_after_b_starts and b_ends_after_a_starts


def _check_depends_on(kb: KnowledgeBase) -> Iterator[Issue]:
    """A dependency must exist in a revision in force alongside the clause's own.

    The graph is built per revision, so r1 and r2 of the same clause id never form
    a false cycle, and an r1 clause cannot depend on a clause only r2 has.
    """
    holders: dict[str, list[PolicyRevision]] = defaultdict(list)
    for revision in kb.policies:
        for clause in revision.clauses:
            holders[clause.clause_id].append(revision)
    graph: dict[_Node, set[_Node]] = defaultdict(set)
    for revision in kb.policies:
        for clause in revision.clauses:
            node = _Node(revision.path, clause.clause_id)
            for target in clause.depends_on:
                live = [r for r in holders.get(target, []) if _overlaps(revision, r)]
                if not live:
                    yield Issue(
                        "DEPENDS_MISSING", f"{node.path}#{node.clause_id}", target
                    )
                graph[node] |= {_Node(r.path, target) for r in live}
    visiting: set[_Node] = set()
    done: set[_Node] = set()

    def visit(node: _Node, path: tuple[str, ...]) -> Iterator[Issue]:
        if node in done:
            return
        if node in visiting:
            yield Issue(
                "DEPENDS_CYCLE", node.clause_id, " -> ".join((*path, node.clause_id))
            )
            return
        visiting.add(node)
        for target in sorted(graph.get(node, ())):
            yield from visit(target, (*path, node.clause_id))
        visiting.discard(node)
        done.add(node)

    for node in sorted(graph):
        yield from visit(node, ())
