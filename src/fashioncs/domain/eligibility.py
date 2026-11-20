"""Evaluate the typed decision rules authored in policy revisions.

``evaluate`` is generic: outcomes are checked in order and the first whose
comparisons all hold wins (``first_match``). A comparison on a condition that has
no binding stops the evaluation and reports the missing condition, because a later
outcome may only be reached when the earlier one is known not to hold.

``return_eligibility`` applies the returns revision of an order's snapshot to one
returned item.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from fashioncs.knowledge.sources import Comparison, Decision, ParamValue, PolicyRevision

# Conditions about the item's state that a manufacturing defect waives (RET-2.3:
# defective items are accepted within the window even after being tried on).
ITEM_STATE_CONDITIONS = frozenset({"used", "tags_attached"})
DEFECT_CONDITION = "has_defect"


class Result(StrEnum):
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    APPLIES = "applies"
    DOES_NOT_APPLY = "does_not_apply"


@dataclass(frozen=True, slots=True)
class Evaluation:
    """``result`` is None when a condition is unbound or no outcome matched."""

    result: Result | None
    reason_code: str | None = None
    missing: tuple[str, ...] = ()


def _holds(comparison: Comparison, left: ParamValue, right: ParamValue) -> bool:
    match comparison.op:
        case "eq":
            return left == right
        case "ne":
            return left != right
    if isinstance(left, bool) or isinstance(right, bool):
        raise TypeError(f"{comparison.cond}: ordering needs numbers, not booleans")
    if not isinstance(left, int) or not isinstance(right, int):
        raise TypeError(f"{comparison.cond}: ordering needs numbers")
    match comparison.op:
        case "lt":
            return left < right
        case "le":
            return left <= right
        case "gt":
            return left > right
        case _:
            return left >= right


def evaluate(
    decision: Decision,
    bindings: Mapping[str, ParamValue],
    params: Mapping[str, ParamValue],
) -> Evaluation:
    """First-match evaluation of ``decision`` with condition and param values."""
    for outcome in decision.outcomes:
        matched = True
        for comparison in outcome.when:
            if comparison.cond not in bindings:
                return Evaluation(None, missing=(comparison.cond,))
            if comparison.param is not None:
                right = params[comparison.param]
            elif comparison.value is not None:
                right = comparison.value
            else:
                raise ValueError(f"{comparison.cond}: comparison has no right side")
            if not _holds(comparison, bindings[comparison.cond], right):
                matched = False
                break
        if matched:
            return Evaluation(Result(outcome.result), outcome.reason_code)
    return Evaluation(None)


@dataclass(frozen=True, slots=True)
class ReturnDecision:
    eligible: bool
    clause_id: str | None
    reason_code: str | None
    missing: tuple[str, ...] = ()


def return_eligibility(
    revision: PolicyRevision, facts: Mapping[str, ParamValue]
) -> ReturnDecision:
    """Eligibility of one item under ``revision`` (the order's returns revision).

    Every clause whose decision can make an item ineligible is evaluated in clause
    order; the first ineligible outcome decides, except that an item-state
    condition is waived when a defect-exemption clause applies.
    """
    defect_exempt = False
    for clause in revision.clauses:
        decision = clause.decision
        if decision is None or {c.name for c in decision.conditions} != {
            DEFECT_CONDITION
        }:
            continue
        evaluation = evaluate(decision, facts, revision.params)
        defect_exempt = defect_exempt or evaluation.result is Result.APPLIES

    for clause in revision.clauses:
        decision = clause.decision
        if decision is None or not any(
            o.result == Result.INELIGIBLE.value for o in decision.outcomes
        ):
            continue
        evaluation = evaluate(decision, facts, revision.params)
        if evaluation.missing:
            return ReturnDecision(False, clause.clause_id, None, evaluation.missing)
        if evaluation.result is not Result.INELIGIBLE:
            continue
        names = {c.name for c in decision.conditions}
        if defect_exempt and names <= ITEM_STATE_CONDITIONS:
            continue
        return ReturnDecision(False, clause.clause_id, evaluation.reason_code)
    return ReturnDecision(True, None, None)
