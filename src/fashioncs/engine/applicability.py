"""Deterministic applicability check at the clause pick (Phase 7.3).

The paid applicability verifier of ``phase-03-rag.md`` 3.7 is retired: every
reply is rendered by code (coordinator decision on s43). The risk it covered
stays: a wrong selection is rendered faithfully. Before a policy reply is
rendered, its picked clauses are checked against the clause metadata of the
snapshot in force for the conversation's subject (today, or an order's date):

- revision: each clause is the one of the revision in force on the subject day;
- ``depends_on``: every clause a picked clause depends on is picked too (the
  exceptions are shown with the rule; ``RET-2.4`` with ``RET-2.1`` under r2);
- text: a clause shown with its text shows the snapshot's text, rendered with
  the revision's parameters (the lookup's output is not trusted for it);
- nothing extra: every clause after the first is in the first one's
  ``depends_on`` closure, from the snapshot (not the lookup's ``depends_on``);
- conditions: a clause shown with an outcome (eligible, ineligible) must give
  that outcome for the subject's bound facts, by the clause's typed decision.
  No pick point in the engine shows an outcome or has an order as its subject
  today: those two paths are exercised by the offline measurement only.

A condition written only in prose is not checked by code (``UNCHECKED``): a
clause carrying one is reported ``unchecked``, never ``applicable``. Clauses
with no condition are listed in ``UNCONDITIONAL``, so every clause of the
corpus is classified explicitly (a test fails on a new clause until it is).

On ``not_applicable`` the reply is not rendered: the flow asks the customer to
rephrase (``POLICY_UNCLEAR``), or hands off when the subject is a specific order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from fashioncs.domain.eligibility import evaluate
from fashioncs.knowledge.chunks import render_params
from fashioncs.knowledge.snapshot import PolicySnapshot
from fashioncs.knowledge.sources import Decision, ParamValue
from fashioncs.tools.ports import PolicyClause

Verdict = Literal["applicable", "unchecked", "not_applicable"]
Action = Literal["render", "clarify", "handoff"]

# Conditions only in prose (verbatim fragments of the clause text, a test holds
# them to it), per clause id: code cannot check them, so the clause is reported
# unchecked. Hand-classified on 2026-11-22 (``phase-07-eval.md``, coordinator
# decisions on s43 and s44).
UNCHECKED: Mapping[str, tuple[str, ...]] = {
    "EXC-1.2": ("chưa giặt", "không có mùi lạ"),
    "EXC-1.3": ("khi còn hàng", "đổi sang mẫu khác"),
    "LOY-1.1": (
        "đã giao thành công và không bị trả lại",
        "lên hạng Bạc",
        "lên hạng Vàng",
    ),
    "LOY-1.2": ("Thành viên hạng Bạc", "Thành viên hạng Vàng"),
    "LOY-1.3": ("tổng giá trị đơn đã giao từ",),
    "PAY-1.1": ("cho đơn online", "Tại cửa hàng"),
    "PAY-1.3": (
        "Đơn chọn chuyển khoản",
        "Quá thời hạn này mà cửa hàng chưa nhận được tiền",
    ),
    "RET-2.2": ("chưa giặt", "không có mùi lạ"),
    "RET-3.1": ("Đơn thanh toán khi nhận hàng",),
    "SHP-1.1": ("Giao nhanh áp dụng tại một số thành phố lớn",),
    "SHP-1.3": ("Nhận tại cửa hàng",),
    "SHP-1.4": ("Với đơn thanh toán khi nhận hàng", "Đơn đã chuyển khoản trước"),
    "WAR-1.1": ("lỗi đường may, khóa kéo và cúc áo", "nếu không sửa được"),
    "WAR-1.2": (
        "hao mòn do sử dụng thông thường",
        "hư hỏng do giặt, phơi hoặc ủi không đúng hướng dẫn",
    ),
}
# Clauses with no condition at all (a rule, a statement, a procedure, a scope
# that covers every order): judgement calls, marked (J) in phase-07.
UNCONDITIONAL = frozenset(
    {"LOY-1.4", "PAY-1.4", "PRV-1.1", "PRV-1.2", "PRV-1.3", "RET-1.1", "WAR-1.3"}
)


@dataclass(frozen=True, slots=True)
class Picked:
    """A clause the engine is about to render, as the selection names it."""

    clause_id: str
    doc_id: str
    revision: int
    # Shown with an outcome for the subject ("ineligible", "window_expired");
    # None: the clause's general rule, no outcome claimed.
    outcome: tuple[str, str | None] | None = None
    text: str | None = None  # the text to be shown; None: not shown here


@dataclass(frozen=True, slots=True)
class Subject:
    """What the reply is about: the day whose policy applies, and the facts."""

    day: date
    order_id: str | None = None
    facts: Mapping[str, ParamValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Check:
    verdict: Verdict
    reasons: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()  # picked clauses with prose-only conditions
    order_scoped: bool = False

    @property
    def action(self) -> Action:
        if self.verdict != "not_applicable":
            return "render"
        return "handoff" if self.order_scoped else "clarify"


def with_closure(
    top: PolicyClause, returned: Sequence[PolicyClause]
) -> tuple[PolicyClause, ...]:
    """``top`` and, breadth first, every clause it depends on that the lookup
    returned (a dependency it did not return is left out: the check names it)."""
    by_id = {c.clause_id: c for c in returned}
    shown: dict[str, PolicyClause] = {top.clause_id: top}
    queue = list(top.depends_on)
    while queue:
        clause_id = queue.pop(0)
        if clause_id in shown or clause_id not in by_id:
            continue
        shown[clause_id] = by_id[clause_id]
        queue.extend(by_id[clause_id].depends_on)
    return tuple(shown.values())


def picked(clauses: Sequence[PolicyClause]) -> tuple[Picked, ...]:
    return tuple(
        Picked(c.clause_id, c.doc_id, c.revision, text=c.text) for c in clauses
    )


def _closure_ids(top: str, snapshot: PolicySnapshot) -> set[str]:
    out, queue = {top}, [top]
    while queue:
        found = snapshot.clause(queue.pop(0))
        if found is None:
            continue
        for dep in found[1].depends_on:
            if dep not in out:
                out.add(dep)
                queue.append(dep)
    return out


def check_selection(
    picked: Sequence[Picked], subject: Subject, snapshot: PolicySnapshot
) -> Check:
    """The verdict for a selection; ``snapshot`` is the one in force on
    ``subject.day`` (the caller resolves it; checked here)."""
    if snapshot.as_of != subject.day:
        raise ValueError(f"snapshot of {snapshot.as_of}, subject day {subject.day}")
    reasons: list[str] = []
    ids = {p.clause_id for p in picked}
    if not picked:
        reasons.append("nothing picked")
    top = picked[0].clause_id if picked else ""
    allowed = _closure_ids(top, snapshot) if picked else set()
    for p in picked:
        if p.clause_id not in allowed:
            reasons.append(f"{p.clause_id} is not a dependency of {top}")
        found = snapshot.clause(p.clause_id)
        if found is None:
            reasons.append(f"{p.clause_id} is not in force on {subject.day}")
            continue
        revision, clause = found
        if (revision.doc_id, revision.revision) != (p.doc_id, p.revision):
            reasons.append(
                f"{p.clause_id} r{p.revision} picked, r{revision.revision} in force"
            )
        if missing := sorted(set(clause.depends_on) - ids):
            reasons.append(f"{p.clause_id} shown without {missing}")
        if p.text is not None and p.text != render_params(clause.text, revision.params):
            reasons.append(f"{p.clause_id} shown with a text not in force")
        if p.outcome is not None:
            reasons += _outcome(p, clause.decision, subject, revision.params)
    unchecked = tuple(sorted(ids & set(UNCHECKED)))
    order_scoped = subject.order_id is not None
    if reasons:
        return Check("not_applicable", tuple(reasons), unchecked, order_scoped)
    verdict: Verdict = "unchecked" if unchecked else "applicable"
    return Check(verdict, (), unchecked, order_scoped)


def _outcome(
    p: Picked,
    decision: Decision | None,
    subject: Subject,
    params: Mapping[str, ParamValue],
) -> list[str]:
    if decision is None:
        return [f"{p.clause_id} shown with an outcome it does not decide"]
    found = evaluate(decision, subject.facts, params)
    if found.result is None:
        return [f"{p.clause_id} outcome needs {list(found.missing)}"]
    got = (found.result.value, found.reason_code)
    if p.outcome != got:
        return [f"{p.clause_id} shown as {p.outcome}, the facts give {got}"]
    return []
