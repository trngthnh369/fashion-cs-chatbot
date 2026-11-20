"""Each validation rule must fire on a dataset or knowledge base broken in its way.

Rule cases call the one check that owns the code (fast); the full ``validate`` runs
only for the clean data, the structural gate and the crash handling.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path

import pytest

from fashioncs.data.dataset import Dataset, Row
from fashioncs.data.validate import Issue, run_check, validate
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
from fashioncs.data.validate.issues import Check
from fashioncs.data.validate.knowledge import check_knowledge
from fashioncs.data.validate.orders import check_orders
from fashioncs.knowledge.sources import Clause, KnowledgeBase, PolicyRevision

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAND_SHEET = REPO_ROOT / "knowledge" / "brand.md"
Tables = dict[str, list[Row]]
Change = Callable[[Tables], None]


def _codes(issues: list[Issue]) -> set[str]:
    return {issue.code for issue in issues}


def _mutated(dataset: Dataset, change: Change, *tables: str) -> Dataset:
    """Copy only the tables a change touches; the shared rows stay untouched."""
    copied = dict(dataset.tables)
    for name in tables:
        copied[name] = copy.deepcopy(dataset.tables[name])
    change(copied)
    return Dataset(seed=dataset.seed, as_of=dataset.as_of, tables=copied)


def _first(tables: Tables, table: str, **match: object) -> Row:
    return next(r for r in tables[table] if all(r[k] == v for k, v in match.items()))


def test_shipped_data_and_knowledge_validate_clean(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    assert validate(dataset, knowledge, BRAND_SHEET) == []


# --- Dataset rules ------------------------------------------------------------------


def _break_reference(t: Tables) -> None:
    t["variants"][0]["style_code"] = "NOPE"


def _duplicate_customer(t: Tables) -> None:
    t["customers"].append(dict(t["customers"][0]))


def _unknown_promo_scope(t: Tables) -> None:
    _first(t, "promotions", promo_id="P-WINTER26")["scope_values"] = ["NOPE"]


def _unknown_care_ref(t: Tables) -> None:
    t["styles"][0]["care_ref"] = "CARE-99"


def _too_many_categories(t: Tables) -> None:
    for n in range(3):
        extra = dict(t["categories"][0])
        extra["category_code"] = f"X{n}"
        t["categories"].append(extra)


def _no_inactive_style(t: Tables) -> None:
    for style in t["styles"]:
        style["active"] = True


def _stock_too_full(t: Tables) -> None:
    for cell in t["stock"]:
        cell["qty"] = max(cell["qty"], 5)


def _missing_stock_cell(t: Tables) -> None:
    t["stock"].pop()


def _bad_barcode(t: Tables) -> None:
    code = t["variants"][0]["barcode"]
    t["variants"][0]["barcode"] = code[:-1] + str((int(code[-1]) + 1) % 10)


def _missing_price(t: Tables) -> None:
    sku = t["variants"][0]["sku"]
    t["prices"] = [p for p in t["prices"] if p["sku"] != sku]


def _overlapping_price(t: Tables) -> None:
    row = dict(t["prices"][0])
    row["price_id"] = row["price_id"] + "-dup"
    t["prices"].append(row)


def _ambiguous_promotions(t: Tables) -> None:
    twin = dict(_first(t, "promotions", promo_id="P-WINTER26"))
    twin["promo_id"] = "P-WINTER26-TWIN"
    t["promotions"].append(twin)


def _tier_value_drift(t: Tables) -> None:
    _first(t, "promotions", promo_id="P-TIER-GOLD")["value"] = 12


def _no_expired_promotion(t: Tables) -> None:
    for promo in t["promotions"]:
        promo["valid_to"] = None


def _nothing_ends_today(t: Tables) -> None:
    for promo in t["promotions"]:
        if promo["valid_to"] is not None and promo["valid_to"] > "2026-11-20":
            promo["valid_to"] = None


def _wrong_order_total(t: Tables) -> None:
    t["orders"][0]["total_vnd"] += 1_000


def _wrong_discount(t: Tables) -> None:
    t["orders"][0]["discount_vnd"] += 5_000


def _wrong_line_price(t: Tables) -> None:
    t["order_lines"][0]["unit_price"] -= 1_000


def _sale_flag_dropped(t: Tables) -> None:
    line = _first(t, "order_lines", sale_item=True)
    line["sale_item"] = False
    line["promo_ids"] = []


def _order_without_lines(t: Tables) -> None:
    order_id = t["orders"][0]["order_id"]
    t["order_lines"] = [ln for ln in t["order_lines"] if ln["order_id"] != order_id]


def _unshippable_order(t: Tables) -> None:
    t["orders"][0]["shipping_method"] = "drone"


def _wrong_order_tier(t: Tables) -> None:
    order = t["orders"][0]
    order["customer_tier_at_order"] = (
        "gold" if order["customer_tier_at_order"] != "gold" else "member"
    )


def _sale_item_returned_under_r2(t: Tables) -> None:
    order = _first(t, "orders", order_id="LS-90004")
    order["status"] = "returned"


def _status_disagrees_with_events(t: Tables) -> None:
    _first(t, "orders", status="cancelled")["status"] = "delivered"


def _wrong_customer_tier(t: Tables) -> None:
    customer = _first(t, "customers", tier="member")
    customer["tier"] = "gold"


def _real_looking_phone(t: Tables) -> None:
    t["customers"][0]["phone"] = "0912345678"


def _duplicate_phone(t: Tables) -> None:
    t["customers"][1]["phone"] = t["customers"][0]["phone"]


def _unverified_ward(t: Tables) -> None:
    t["customers"][0]["ward"] = "Phường Không Có Nguồn"


def _missing_fixture(t: Tables) -> None:
    t["orders"] = [o for o in t["orders"] if o["order_id"] != "LS-90003"]


def _fixture_moved(t: Tables) -> None:
    _first(t, "orders", order_id="LS-90001")["placed_at"] = "2026-10-01T05:00:00Z"


def _missing_size_band(t: Tables) -> None:
    t["size_fit_rules"] = [r for r in t["size_fit_rules"] if r["size"] != "M"]


DATASET_RULES: list[tuple[Change, tuple[str, ...], Check, str]] = [
    (_break_reference, ("variants",), check_references, "REF"),
    (_duplicate_customer, ("customers",), check_references, "DUPLICATE_KEY"),
    (_unknown_promo_scope, ("promotions",), check_references, "PROMO_SCOPE"),
    (_unknown_care_ref, ("styles",), check_references, "CARE_REF"),
    (_too_many_categories, ("categories",), check_catalog_shape, "COUNT_RANGE"),
    (_no_inactive_style, ("styles",), check_catalog_shape, "NO_INACTIVE_STYLE"),
    (_stock_too_full, ("stock",), check_catalog_shape, "ZERO_STOCK_SHARE"),
    (_missing_stock_cell, ("stock",), check_catalog_shape, "STOCK_CELLS"),
    (_bad_barcode, ("variants",), check_catalog_shape, "BARCODE"),
    (_missing_price, ("prices",), check_prices, "NO_PRICE"),
    (_overlapping_price, ("prices",), check_prices, "PRICE_OVERLAP"),
    (_ambiguous_promotions, ("promotions",), check_promotions, "PROMO_AMBIGUOUS"),
    (_tier_value_drift, ("promotions",), check_promotions, "TIER_PROMO_MISMATCH"),
    (_no_expired_promotion, ("promotions",), check_promotions, "NO_EXPIRED_PROMO"),
    (_nothing_ends_today, ("promotions",), check_promotions, "NO_PROMO_ENDING_TODAY"),
    (_wrong_order_total, ("orders",), check_orders, "ORDER_TOTALS"),
    (_wrong_discount, ("orders",), check_orders, "ORDER_TOTALS"),
    (_wrong_line_price, ("order_lines",), check_orders, "ORDER_LINE_PRICE"),
    (_sale_flag_dropped, ("order_lines",), check_orders, "ORDER_LINE_PROMOS"),
    (_order_without_lines, ("order_lines",), check_orders, "ORDER_NO_LINES"),
    (_unshippable_order, ("orders",), check_orders, "ORDER_SHIPPING"),
    (_wrong_order_tier, ("orders",), check_orders, "ORDER_TIER"),
    (_sale_item_returned_under_r2, ("orders",), check_orders, "RETURN_VS_POLICY"),
    (_status_disagrees_with_events, ("orders",), check_orders, "TIMELINE"),
    (_wrong_customer_tier, ("customers",), check_orders, "CUSTOMER_STATS"),
    (_real_looking_phone, ("customers",), check_synthetic_pii, "REAL_PHONE_RISK"),
    (_duplicate_phone, ("customers",), check_synthetic_pii, "DUPLICATE_PHONE"),
    (_unverified_ward, ("customers",), check_synthetic_pii, "UNVERIFIED_PLACE"),
    (_missing_fixture, ("orders",), check_fixtures, "FIXTURE_MISSING"),
    (_fixture_moved, ("orders",), check_fixtures, "FIXTURE_REVISION"),
    (_missing_size_band, ("size_fit_rules",), check_size_tables, "SIZE_TABLES"),
]


@pytest.mark.parametrize(
    ("change", "tables", "check", "code"),
    DATASET_RULES,
    ids=[code + ":" + change.__name__ for change, _, _, code in DATASET_RULES],
)
def test_dataset_rule_fires(
    dataset: Dataset,
    knowledge: KnowledgeBase,
    change: Change,
    tables: tuple[str, ...],
    check: Check,
    code: str,
) -> None:
    issues = list(check(_mutated(dataset, change, *tables), knowledge))

    assert code in _codes(issues), issues[:5]


def test_brand_sheet_must_match_the_stores(dataset: Dataset) -> None:
    def rename(t: Tables) -> None:
        _first(t, "locations", location_code="HN01")["hours"] = "08:00-20:00"

    issues = list(
        check_brand_sheet(_mutated(dataset, rename, "locations"), BRAND_SHEET)
    )

    assert "BRAND_SHEET" in _codes(issues)


# --- Knowledge rules ----------------------------------------------------------------


def _replace_clause(
    knowledge: KnowledgeBase, doc_id: str, target: str, **update: object
) -> KnowledgeBase:
    policies: list[PolicyRevision] = []
    for revision in knowledge.policies:
        if revision.doc_id == doc_id:
            clauses = tuple(
                c.model_copy(update=update) if c.clause_id == target else c
                for c in revision.clauses
            )
            revision = revision.model_copy(update={"clauses": clauses})
        policies.append(revision)
    return knowledge.model_copy(update={"policies": tuple(policies)})


def _replace_revision(
    knowledge: KnowledgeBase, doc_id: str, number: int, **update: object
) -> KnowledgeBase:
    policies = tuple(
        r.model_copy(update=update) if (r.doc_id, r.revision) == (doc_id, number) else r
        for r in knowledge.policies
    )
    return knowledge.model_copy(update={"policies": policies})


def _clause(knowledge: KnowledgeBase, doc_id: str, clause_id: str) -> Clause:
    revision = knowledge.revisions(doc_id)[-1]
    return next(c for c in revision.clauses if c.clause_id == clause_id)


def _knowledge_codes(dataset: Dataset, kb: KnowledgeBase) -> set[str]:
    return _codes(list(check_knowledge(dataset, kb)))


@pytest.mark.parametrize(
    ("render", "code"),
    [
        ("Lưu {{param:not_a_param}} ngày.", "SLOT_UNRESOLVED"),
        ("Lưu {{days:transcript_retention_days}} ngày.", "SLOT_KIND"),
        ("Lưu {{transcript_retention_days}} ngày.", "SLOT_MALFORMED"),
        ("Lưu {{param:Transcript_Retention_Days}} ngày.", "SLOT_MALFORMED"),
        ("Lưu {{param:transcript_retention_days} ngày.", "SLOT_MALFORMED"),
        ("Nội dung được lưu trong 90 ngày.", "LITERAL_NUMBER"),
    ],
)
def test_bad_slots_and_numbers_in_renderings_are_rejected(
    dataset: Dataset, knowledge: KnowledgeBase, render: str, code: str
) -> None:
    broken = _replace_clause(knowledge, "privacy", "PRV-1.2", render_vi=render)

    assert code in _knowledge_codes(dataset, broken)


def test_clause_ids_must_carry_the_document_prefix_once(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    wrong_prefix = _replace_clause(knowledge, "privacy", "PRV-1.1", clause_id="RET-9")
    revision = knowledge.revisions("privacy")[0]
    doubled = _replace_revision(
        knowledge,
        "privacy",
        revision.revision,
        clauses=(*revision.clauses, revision.clauses[0]),
    )

    assert "CLAUSE_PREFIX" in _knowledge_codes(dataset, wrong_prefix)
    assert "CLAUSE_DUPLICATE" in _knowledge_codes(dataset, doubled)


def test_missing_and_cyclic_depends_on_are_rejected(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    missing = _replace_clause(knowledge, "privacy", "PRV-1.1", depends_on=("PRV-9.9",))
    cyclic = _replace_clause(
        _replace_clause(knowledge, "privacy", "PRV-1.1", depends_on=("PRV-1.2",)),
        "privacy",
        "PRV-1.2",
        depends_on=("PRV-1.1",),
    )

    assert "DEPENDS_MISSING" in _knowledge_codes(dataset, missing)
    assert "DEPENDS_CYCLE" in _knowledge_codes(dataset, cyclic)


def test_depends_on_must_resolve_in_a_revision_in_force_at_the_same_time(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    # RET-2.4 exists only in returns r2, which starts when r1 ends.
    r1 = knowledge.revisions("returns")[0]
    clauses = tuple(
        c.model_copy(update={"depends_on": ("RET-2.4",)})
        if c.clause_id == "RET-2.1"
        else c
        for c in r1.clauses
    )
    broken = _replace_revision(knowledge, "returns", 1, clauses=clauses)

    assert "DEPENDS_MISSING" in _knowledge_codes(dataset, broken)


def test_decision_rules_are_checked(dataset: Dataset, knowledge: KnowledgeBase) -> None:
    decision = _clause(knowledge, "returns", "RET-2.1").decision
    assert decision is not None
    first, second, third = decision.outcomes
    undeclared = first.model_copy(
        update={"when": (first.when[0].model_copy(update={"cond": "mystery"}),)}
    )
    bad_param = second.model_copy(
        update={"when": (second.when[0].model_copy(update={"param": "window_start"}),)}
    )
    two_sides = second.model_copy(
        update={"when": (second.when[0].model_copy(update={"value": 3}),)}
    )
    no_reason = third.model_copy(update={"reason_code": None})
    broken = _replace_clause(
        knowledge,
        "returns",
        "RET-2.1",
        decision=decision.model_copy(
            update={"outcomes": (undeclared, bad_param, two_sides, no_reason)}
        ),
    )

    codes = _knowledge_codes(dataset, broken)

    assert {
        "DECISION_COND",
        "DECISION_PARAM",
        "DECISION_RHS",
        "DECISION_REASON",
    } <= codes


def test_window_start_must_name_a_known_date(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    r2 = knowledge.revisions("returns")[-1]
    params = {**r2.params, "window_start": "ordered_at"}
    broken = _replace_revision(knowledge, "returns", r2.revision, params=params)

    assert "PARAM_VALUE" in _knowledge_codes(dataset, broken)


@pytest.mark.parametrize(
    ("update", "code"),
    [
        ({"effective_to": None}, "REVISION_OVERLAP"),
        ({"effective_to": date(2026, 9, 1)}, "REVISION_GAP"),
        ({"effective_to": date(2025, 1, 1)}, "REVISION_RANGE"),
    ],
)
def test_revisions_must_tile_time(
    dataset: Dataset, knowledge: KnowledgeBase, update: dict[str, object], code: str
) -> None:
    broken = _replace_revision(knowledge, "returns", 1, **update)

    assert code in _knowledge_codes(dataset, broken)


def test_missing_policy_document_is_reported(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    policies = tuple(r for r in knowledge.policies if r.doc_id != "warranty")
    broken = knowledge.model_copy(update={"policies": policies})

    assert "POLICY_MISSING" in _knowledge_codes(dataset, broken)


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ("Giao trong 3 ngày.", "LITERAL_NUMBER"),
        ("Giao trong {{param:days}} ngày.", "SLOT_KIND"),
    ],
)
def test_faq_answers_state_no_numbers_or_slots(
    dataset: Dataset, knowledge: KnowledgeBase, answer: str, code: str
) -> None:
    entry = knowledge.faq.entries[0].model_copy(update={"answer": answer})
    faq = knowledge.faq.model_copy(
        update={"entries": (entry, *knowledge.faq.entries[1:])}
    )
    broken = knowledge.model_copy(update={"faq": faq})

    assert code in _knowledge_codes(dataset, broken)


# --- Runner -------------------------------------------------------------------------


def test_broken_structure_skips_derived_checks_instead_of_crashing(
    dataset: Dataset, knowledge: KnowledgeBase
) -> None:
    def orphan_everything(t: Tables) -> None:
        t["variants"] = t["variants"][:10]

    issues = validate(_mutated(dataset, orphan_everything, "variants"), knowledge)

    assert {"REF", "SKIPPED"} <= _codes(issues)
    assert "CHECK_ERROR" not in _codes(issues)


def test_a_crashing_check_keeps_its_earlier_issues() -> None:
    def half_done() -> Iterator[Issue]:
        yield Issue("FOUND", "x", "found before the crash")
        raise KeyError("boom")

    issues = run_check("half_done", half_done)

    assert [i.code for i in issues] == ["FOUND", "CHECK_ERROR"]
    assert "KeyError" in issues[1].message
    assert "test_validate.py" in issues[1].message


def test_a_missing_brand_sheet_is_an_issue_not_a_crash(
    dataset: Dataset, knowledge: KnowledgeBase, tmp_path: Path
) -> None:
    issues = validate(dataset, knowledge, tmp_path / "no-brand.md")

    assert _codes(issues) == {"CHECK_ERROR"}
