"""The clause-pick applicability check (Phase 7.3) and its offline measurement."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

from engine_support import NOW, TEENCODE, RecordingTools, ok_stub, output
from fashioncs.config import PROJECT_ROOT
from fashioncs.engine.applicability import (
    UNCHECKED,
    UNCONDITIONAL,
    Picked,
    Subject,
    check_selection,
    with_closure,
)
from fashioncs.engine.controller import Controller, TurnInput
from fashioncs.engine.fallback_flow import FallbackAnswer
from fashioncs.engine.render import Ask, AskKind, PolicyClaim
from fashioncs.engine.understanding import Intent
from fashioncs.eval.applicability_eval import (
    PREREGISTERED_MUTANTS,
    measure,
    mutant_cases,
)
from fashioncs.eval.oracle.decisions import answer
from fashioncs.knowledge.chunks import render_params
from fashioncs.knowledge.snapshot import PolicySnapshot, snapshot_at
from fashioncs.knowledge.sources import load_knowledge
from fashioncs.llm.fake import FakeLLM
from fashioncs.llm.port import ToolCall, ToolTurn
from fashioncs.tools.base import ToolResult
from fashioncs.tools.ports import PolicyClause, PolicyQuery, PolicyResult

KB = load_knowledge(PROJECT_ROOT / "knowledge")
R2_DAY = date(2026, 11, 20)  # returns r2 in force
R1_DAY = date(2026, 9, 1)  # returns r1 in force
WINDOW_R2 = ("RET-2.1", "RET-2.2", "RET-2.3", "RET-2.4", "EXC-1.5")


def _pick(
    day: date, *ids: str, outcome: dict[str, tuple[str, str | None]] | None = None
) -> tuple[Picked, ...]:
    snap = snapshot_at(KB, day)
    out = []
    for clause_id in ids:
        found = snap.clause(clause_id)
        assert found is not None, clause_id
        rev, _ = found
        out.append(
            Picked(clause_id, rev.doc_id, rev.revision, (outcome or {}).get(clause_id))
        )
    return tuple(out)


def _check(picked: tuple[Picked, ...], subject: Subject) -> str:
    return check_selection(picked, subject, snapshot_at(KB, subject.day)).verdict


# --- the check -----------------------------------------------------------------------


def test_the_window_rule_with_all_its_exceptions_is_applicable() -> None:
    picked = _pick(R2_DAY, *WINDOW_R2)

    result = check_selection(picked, Subject(R2_DAY), snapshot_at(KB, R2_DAY))

    # RET-2.2 carries prose-only conditions ("chưa giặt"): never "applicable".
    assert result.verdict == "unchecked"
    assert result.unchecked == ("RET-2.2",)
    assert result.action == "render"


def test_the_window_rule_without_the_sale_exclusion_is_not_applicable() -> None:
    picked = _pick(R2_DAY, "RET-2.1", "RET-2.2", "RET-2.3")

    result = check_selection(picked, Subject(R2_DAY), snapshot_at(KB, R2_DAY))

    assert result.verdict == "not_applicable"
    assert "RET-2.1 shown without ['RET-2.4']" in result.reasons
    assert result.action == "clarify"


def test_a_clause_from_another_revision_is_not_applicable() -> None:
    r1 = tuple(Picked(p.clause_id, p.doc_id, 1) for p in _pick(R2_DAY, *WINDOW_R2)[:3])

    assert _check(r1 + _pick(R2_DAY, "RET-2.4", "EXC-1.5"), Subject(R2_DAY)) == (
        "not_applicable"
    )
    assert _check(_pick(R2_DAY, "RET-2.4", "RET-2.3", "EXC-1.5"), Subject(R1_DAY)) == (
        "not_applicable"
    )  # RET-2.4 is not in force under r1


def test_an_outcome_must_be_the_one_the_facts_give() -> None:
    facts = {"delivered": True, "days_since_window_start": 16}
    expired = ("ineligible", "window_expired")
    wrong = _pick(R2_DAY, *WINDOW_R2, outcome={"RET-2.1": ("eligible", None)})
    right = _pick(R2_DAY, *WINDOW_R2, outcome={"RET-2.1": expired})

    assert _check(wrong, Subject(R2_DAY, facts=facts)) == "not_applicable"
    assert _check(right, Subject(R2_DAY, facts=facts)) == "unchecked"
    assert _check(right, Subject(R2_DAY)) == "not_applicable"  # facts unbound


def test_a_failed_check_on_an_order_hands_off() -> None:
    picked = _pick(R2_DAY, "RET-2.1")

    result = check_selection(
        picked, Subject(R2_DAY, order_id="LS-90004"), snapshot_at(KB, R2_DAY)
    )

    assert result.action == "handoff"


def test_every_clause_of_the_corpus_is_classified() -> None:
    ids = {c.clause_id for r in KB.policies for c in r.clauses}
    typed = {c.clause_id for r in KB.policies for c in r.clauses if c.decision}

    assert ids == typed | UNCONDITIONAL | set(UNCHECKED)
    assert not UNCONDITIONAL & (typed | set(UNCHECKED))
    assert sum(len(v) for v in UNCHECKED.values()) == 25  # 28 per clause revision


def test_every_prose_condition_is_quoted_from_its_clause() -> None:
    for r in KB.policies:
        for c in r.clauses:
            for fragment in UNCHECKED.get(c.clause_id, ()):
                assert fragment in c.text, (c.clause_id, r.revision, fragment)


def test_a_clause_outside_the_rules_closure_is_not_applicable() -> None:
    picked = _pick(R2_DAY, *WINDOW_R2, "SHP-1.2")

    assert _check(picked, Subject(R2_DAY)) == "not_applicable"


def test_a_text_other_than_the_revisions_is_not_applicable() -> None:
    (first, *rest) = _pick(R2_DAY, *WINDOW_R2)
    forged = Picked(first.clause_id, first.doc_id, first.revision, text="30 ngày")

    assert _check((forged, *rest), Subject(R2_DAY)) == "not_applicable"


def test_the_closure_follows_what_the_lookup_returned() -> None:
    snap = snapshot_at(KB, R2_DAY)

    def clause(clause_id: str) -> PolicyClause:
        rev, c = snap.clause(clause_id)  # type: ignore[misc]
        return PolicyClause(
            clause_id=clause_id,
            doc_id=rev.doc_id,
            revision=rev.revision,
            title=c.title,
            text=c.text,
            depends_on=c.depends_on,
        )

    returned = [clause(i) for i in ("RET-2.1", "RET-2.4", "RET-2.2", "EXC-1.5")]

    shown = with_closure(returned[0], returned)

    assert [c.clause_id for c in shown] == ["RET-2.1", "RET-2.2", "RET-2.4", "EXC-1.5"]


# --- the measurement (pre-registered thresholds, unchanged) --------------------------


def test_no_mutant_is_accepted_and_known_good_selections_pass() -> None:
    m = measure(KB)

    assert m.accepted == ()
    assert m.false_reject <= 0.05
    assert m.n_mutants < PREREGISTERED_MUTANTS  # hence a bound, not a pass
    assert dict(m.mutants) == {
        "dropped_depends_on": 16,
        "inverted_condition": 28,
        "wrong_revision": 5,
    }
    assert (m.typed_conditions, m.prose_conditions) == (28, 28)
    assert m.blocking() == []


def test_an_empty_generator_fails_the_gate() -> None:
    m = measure(KB)
    empty = replace(m, mutants={k: 0 for k in m.mutants}, goods=0, rejected_goods=())

    assert "applicability: no wrong_revision mutant" in empty.blocking()
    assert "applicability: no known-good selection" in empty.blocking()
    assert "bound undefined" in "\n".join(empty.lines())


def test_the_report_states_a_bound_never_a_pass() -> None:
    text = "\n".join(measure(KB).lines())

    assert "not demonstrable with this corpus" in text
    assert "95% upper bound 6.1%" in text
    assert "passed" not in text


def test_every_inverted_mutant_shows_an_outcome_the_oracle_rejects() -> None:
    mutants, _ = mutant_cases(KB)
    for case in mutants:
        if case.kind != "inverted_condition":
            continue
        target = next(p for p in case.picked if p.outcome is not None)
        rev, clause = snapshot_at(KB, case.subject.day).clause(target.clause_id)  # type: ignore[misc]
        assert clause.decision is not None
        truth = answer(clause.decision.outcomes, case.subject.facts, rev.params)
        assert target.outcome != truth, case.id


# --- the pick in the engine ----------------------------------------------------------


@dataclass
class _RealPolicy(RecordingTools):
    """The canned RET-4.1 against the real corpus, where it is not in force."""

    def policy_snapshot(self, day: date) -> PolicySnapshot:
        return snapshot_at(KB, day)


async def test_a_clause_not_in_force_is_never_shown() -> None:
    llm = FakeLLM(script=[output((Intent.POLICY_FAQ, 0.9))])
    engine = Controller(llm=llm, tools=_RealPolicy(llm), teencode=TEENCODE)

    outcome = await engine.handle(TurnInput("hàng sale có được đổi không"))

    assert outcome.reply is not None
    assert "RET-4.1" not in outcome.reply
    assert not [s for s in outcome.segments if isinstance(s, PolicyClaim)]
    assert Ask(AskKind.POLICY_UNCLEAR) in outcome.segments


@dataclass
class _RealLookup(_RealPolicy):
    """``lookup_policy`` returning the real corpus clauses named in ``returned``."""

    returned: tuple[str, ...] = ()

    async def lookup_policy(self, inp: PolicyQuery) -> ToolResult[PolicyResult]:
        self._seen("lookup_policy", inp)
        snap = snapshot_at(KB, NOW.date())
        clauses = []
        for clause_id in self.returned:
            rev, c = snap.clause(clause_id)  # type: ignore[misc]
            clauses.append(
                PolicyClause(
                    clause_id=clause_id,
                    doc_id=rev.doc_id,
                    revision=rev.revision,
                    title=c.title,
                    text=render_params(c.text, rev.params),
                    depends_on=c.depends_on,
                )
            )
        result = PolicyResult(
            snapshot_id=snap.snapshot_id,
            as_of=NOW.date(),
            clauses=tuple(clauses),
            decision=self.policy_decision,
        )
        return ok_stub(result)


def _fallback(returned: tuple[str, ...]) -> Controller:
    llm = FakeLLM(
        script=[
            output((Intent.OTHER, 0.9)),
            ToolTurn(calls=(ToolCall("t1", "lookup_policy", {"query": "trả hàng"}),)),
            ToolTurn(calls=()),
            FallbackAnswer(kind="policy", clause_id="RET-2.1"),
        ]
    )
    return Controller(
        llm=llm, tools=_RealLookup(llm, returned=returned), teencode=TEENCODE
    )


async def test_the_fallback_shows_the_rule_with_its_exceptions() -> None:
    outcome = await _fallback(WINDOW_R2).handle(TurnInput("đồ mua rồi trả lại sao"))

    claims = [s.clause_id for s in outcome.segments if isinstance(s, PolicyClaim)]
    assert claims == list(WINDOW_R2)


async def test_the_fallback_never_shows_a_rule_without_its_exceptions() -> None:
    outcome = await _fallback(("RET-2.1",)).handle(TurnInput("đồ mua rồi trả lại sao"))

    assert outcome.segments == (Ask(AskKind.POLICY_UNCLEAR),)
