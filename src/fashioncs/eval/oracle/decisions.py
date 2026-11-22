"""The oracle's evaluator of a clause's typed decision (written from the spec).

``knowledge/sources.py`` ``Decision``: outcomes are evaluated in order and the
first whose comparisons all hold wins (``first_match``). A comparison reads a
bound condition against a parameter of the revision or a literal value.
Unbound: no answer (``None``), never a guess. Ordering compares integers only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

Value = int | bool | str
Answer = tuple[str, str | None]  # (result, reason_code)
INVERSE = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le"}


def holds(op: str, left: Value, right: Value) -> bool:
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if isinstance(left, bool) or isinstance(right, bool):
        return False  # an ordering of booleans holds for nothing
    if not isinstance(left, int) or not isinstance(right, int):
        return False
    return {
        "lt": left < right,
        "le": left <= right,
        "gt": left > right,
        "ge": left >= right,
    }[op]


def right_side(cmp: Any, params: Mapping[str, Value]) -> Value:
    return params[cmp.param] if cmp.param is not None else cmp.value


def answer(
    outcomes: Sequence[Any],
    bindings: Mapping[str, Value],
    params: Mapping[str, Value],
    flipped: tuple[int, int] | None = None,
) -> Answer | None:
    """The first outcome whose comparisons hold; ``flipped`` = (outcome,
    comparison) whose operator is inverted (a mutant's reading)."""
    for i, outcome in enumerate(outcomes):
        matched = True
        for j, cmp in enumerate(outcome.when):
            if cmp.cond not in bindings:
                return None
            op = INVERSE[cmp.op] if flipped == (i, j) else cmp.op
            if not holds(op, bindings[cmp.cond], right_side(cmp, params)):
                matched = False
                break
        if matched:
            return outcome.result, outcome.reason_code
    return None
