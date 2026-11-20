"""Validation of the generated dataset and the authored knowledge files.

Every check yields ``Issue`` records instead of raising, so one run reports all
problems. ``fashioncs validate`` and ``fashioncs seed`` refuse to proceed on any
issue. Issue codes are stable: tests assert on them.

Structural checks (keys, references, knowledge files) run first. The derived checks
recompute prices, tiers and revisions and assume a sound structure, so they are
skipped, with an explicit ``SKIPPED`` issue, when the structure is broken. A check
that crashes keeps the issues it had already found and adds ``CHECK_ERROR``.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

from fashioncs.data.dataset import Dataset
from fashioncs.data.validate.dataset import (
    check_brand_sheet,
    check_catalog_shape,
    check_fixtures,
    check_prices,
    check_promotions,
    check_references,
    check_size_tables,
    check_synthetic_pii,
)
from fashioncs.data.validate.issues import Check, Issue
from fashioncs.data.validate.knowledge import check_knowledge
from fashioncs.data.validate.orders import check_orders
from fashioncs.knowledge.sources import KnowledgeBase

__all__ = ["BLOCKING_CODES", "DERIVED_CHECKS", "STRUCTURAL_CHECKS", "Issue", "validate"]

BLOCKING_CODES = frozenset(
    {
        "REF",
        "DUPLICATE_KEY",
        "POLICY_MISSING",
        "REVISION_OVERLAP",
        "REVISION_GAP",
        "REVISION_RANGE",
    }
)
STRUCTURAL_CHECKS: tuple[Check, ...] = (check_references, check_knowledge)
DERIVED_CHECKS: tuple[Check, ...] = (
    check_catalog_shape,
    check_prices,
    check_promotions,
    check_orders,
    check_synthetic_pii,
    check_fixtures,
    check_size_tables,
)


def validate(
    dataset: Dataset, knowledge: KnowledgeBase, brand_sheet: Path | None = None
) -> list[Issue]:
    """Run every check; an empty list means the data is consistent."""
    issues: list[Issue] = []
    for check in STRUCTURAL_CHECKS:
        issues += run_check(check.__name__, partial(check, dataset, knowledge))
    blocking = sorted({i.code for i in issues if i.code in BLOCKING_CODES})
    if blocking:
        issues.append(
            Issue(
                "SKIPPED", "derived checks", f"structure broken: {', '.join(blocking)}"
            )
        )
    else:
        for check in DERIVED_CHECKS:
            issues += run_check(check.__name__, partial(check, dataset, knowledge))
    if brand_sheet is not None:
        issues += run_check(
            "check_brand_sheet", partial(check_brand_sheet, dataset, brand_sheet)
        )
    return issues


def run_check(name: str, check: Callable[[], Iterator[Issue]]) -> list[Issue]:
    """Collect a check's issues; a crash is reported, never swallowed or fatal.

    Issues yielded before the crash are kept. ``Exception`` (not ``BaseException``)
    so Ctrl-C still stops the run.
    """
    issues: list[Issue] = []
    try:
        for issue in check():
            issues.append(issue)
    except Exception as exc:  # reported below: the run must finish
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(frame.filename).name}:{frame.lineno}"
        issues.append(
            Issue("CHECK_ERROR", name, f"{type(exc).__name__} at {where}: {exc}")
        )
    return issues
