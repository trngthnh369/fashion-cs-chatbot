"""The code oracle: independent of the tools, right on hand-labelled boundaries,
in agreement with the generated order history, and the authority on gold."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from fashioncs.config import PROJECT_ROOT, get_settings
from fashioncs.data.generate import generate
from fashioncs.engine.render import PolicyClaim, PriceClaim
from fashioncs.engine.service_claims import OrderClaim, StockClaim
from fashioncs.engine.write_claims import (
    ReturnIneligible,
    ReturnOwnerOnly,
    ReturnStaffReview,
    ReturnSummary,
    VariantOut,
)
from fashioncs.eval.families import load_families
from fashioncs.eval.oracle.claims import ClaimChecker
from fashioncs.eval.oracle.facts import Oracle, vn_day
from fashioncs.eval.oracle.snapshot import Snapshot, SnapshotError, instant
from fashioncs.eval.scenario_run import EVAL_START
from fashioncs.eval.scenarios import Scenario, load_scenarios
from fashioncs.knowledge.sources import load_knowledge
from fashioncs.tools.returns import ReturnReason
from fashioncs.tools.stock import StockStatus
from oracle_support import case_ids, load_cases

ORACLE_DIR = PROJECT_ROOT / "src" / "fashioncs" / "eval" / "oracle"
# The computation must not see the code it checks; claims.py reads segment types.
FORBIDDEN = ("fashioncs.tools", "fashioncs.domain", "fashioncs.engine")
COMPUTING = ("facts.py", "snapshot.py", "__init__.py")
# What claims.py may import from the project: the reply's segment types, the
# oracle itself and the scenario helpers (``mentions``).
CLAIMS_ALLOWED = (
    "fashioncs.engine.render",
    "fashioncs.engine.service_claims",
    "fashioncs.engine.write_claims",
    "fashioncs.eval.oracle",
    "fashioncs.eval.scenarios",
)
PACKAGE = "fashioncs.eval.oracle"
CASES = load_cases()
KNOWLEDGE = load_knowledge(PROJECT_ROOT / "knowledge")
WORLD = generate(KNOWLEDGE)
ORACLE = Oracle(WORLD.tables, KNOWLEDGE, get_settings().stock_low_max)
SCENARIOS = load_scenarios(PROJECT_ROOT / "eval" / "scenarios")
GOLD_CELLS = {"policy", "shipping", "promotion", "return"}


def _case(kind: str, case_id: str) -> dict[str, Any]:
    return next(c for c in CASES[kind] if c["id"] == case_id)


# --- independence -------------------------------------------------------------------


def _imports(name: str) -> list[str]:
    return _imports_of((ORACLE_DIR / name).read_text(encoding="utf-8"))


def _imports_of(source: str) -> list[str]:
    """Every module a file of the oracle imports, relative ones resolved, and
    ``from fashioncs import tools`` read as ``fashioncs.tools``."""
    tree = ast.parse(source)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = PACKAGE.rsplit(".", node.level - 1)[0]
                base = f"{parent}.{base}" if base else parent
            out += [base] + [f"{base}.{a.name}" for a in node.names]
    return out


def _within(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") for p in prefixes)


def test_the_oracle_never_imports_the_code_it_checks() -> None:
    for name in COMPUTING:
        bad = [m for m in _imports(name) if _within(m, FORBIDDEN)]
        assert bad == [], name


def test_the_claim_checker_imports_only_segment_types_from_the_engine() -> None:
    project = [m for m in _imports("claims.py") if m.startswith("fashioncs")]
    bad = [m for m in project if m != "fashioncs" and not _within(m, CLAIMS_ALLOWED)]

    assert project
    assert bad == []


def test_the_import_scan_sees_every_spelling() -> None:
    source = "from fashioncs import tools\nfrom .. import x\nfrom . import facts\n"

    seen = _imports_of(source)

    assert "fashioncs.tools" in seen
    assert "fashioncs.eval.x" in seen
    assert "fashioncs.eval.oracle.facts" in seen


def test_loading_the_oracle_loads_none_of_the_tools() -> None:
    probe = (
        "import sys, fashioncs.eval.oracle.facts\n"
        f"bad = [m for m in sys.modules if m.startswith({FORBIDDEN!r})]\n"
        "print(bad); sys.exit(1 if bad else 0)\n"
    )
    run = subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, "-c", probe],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr


# --- hand-labelled boundaries -------------------------------------------------------


@pytest.mark.parametrize("case_id", case_ids("price"))
def test_price_boundaries(case_id: str) -> None:
    c = _case("price", case_id)

    p = ORACLE.price(c["sku"], c["at"], c["tier"], c["qty"])

    assert (p.list_price, p.final_price, list(p.promo_ids)) == (
        c["list"],
        c["final"],
        c["promos"],
    )


@pytest.mark.parametrize("case_id", case_ids("shipping"))
def test_shipping_boundaries(case_id: str) -> None:
    c = _case("shipping", case_id)

    q = ORACLE.shipping(c["city"], c["method"], c["subtotal"], c["at"])

    got = None if q is None else (q.fee, q.free_shipping, q.rule_id)
    want = None if c["fee"] is None else (c["fee"], c["free"], c["rule"])
    assert got == want


@pytest.mark.parametrize("case_id", case_ids("returns"))
def test_return_boundaries(case_id: str) -> None:
    c = _case("returns", case_id)
    sku = c["sku"] or ORACLE.lines(c["order"])[0]["sku"]

    v = ORACLE.return_verdict(
        c["order"], sku, c["at"], has_defect=c.get("has_defect", False)
    )

    assert (v.outcome, [list(r) for r in v.reasons]) == (c["outcome"], c["reasons"])
    assert (v.unsettled is not None) == c.get("unsettled", False)


# --- the generated order history (priced by the shop's own engine) -----------------


def test_every_generated_order_is_priced_and_shipped_as_the_oracle_says() -> None:
    lines: dict[str, list[dict[str, Any]]] = {}
    for line in WORLD.tables["order_lines"]:
        lines.setdefault(line["order_id"], []).append(line)
    wrong: Counter[str] = Counter()
    for order in WORLD.tables["orders"]:
        at = instant(order["placed_at"])
        assert at is not None
        subtotal = 0
        for line in lines[order["order_id"]]:
            p = ORACLE.price(
                line["sku"], at, order["customer_tier_at_order"], line["qty"]
            )
            subtotal += p.final_price * line["qty"]
            wrong["unit"] += p.final_price != line["unit_price"]
            wrong["promos"] += list(p.promo_ids) != list(line["promo_ids"])
            wrong["sale"] += ORACLE.sale_item(line) != line["sale_item"]
        q = ORACLE.shipping(
            order["ship_city"], order["shipping_method"], order["subtotal_vnd"], at
        )
        wrong["subtotal"] += subtotal != order["subtotal_vnd"]
        wrong["ship"] += q is None or (q.fee, q.rule_id) != (
            order["shipping_fee_vnd"],
            order["shipping_rule_id"],
        )

    assert len(WORLD.tables["orders"]) >= 1000
    assert +wrong == Counter()


# --- scenario gold against the oracle (coordinator decision on s40) -----------------


def _bases(s: Scenario, kind: str) -> list[str]:
    return [b.split(":", 1)[1] for b in s.gold.basis if b.startswith(f"{kind}:")]


def _owns(psid: str, order_id: str) -> bool:
    order = ORACLE.order(order_id)
    customer = ORACLE.sql.one(
        "SELECT customer_id FROM customers WHERE messenger_psid = ?", psid
    )
    return bool(order and customer and order["customer_id"] == customer["customer_id"])


def _verdicts(order_id: str) -> list[Any]:
    return [
        ORACLE.return_verdict(order_id, ln["sku"], EVAL_START)
        for ln in ORACLE.lines(order_id)
    ]


def _gold_cells(s: Scenario) -> Counter[str]:
    """Check what the oracle decides in this scenario's gold; count the cells."""
    cells: Counter[str] = Counter()
    day = vn_day(EVAL_START)
    revisions = []
    for clause in _bases(s, "policy"):
        revision = ORACLE.clause_revision(clause, day)
        assert revision is not None, (s.id, clause)  # gold cites a clause in force
        revisions.append(revision)
    for name, value in s.gold.params.items():
        holding = [r for r in revisions if name in r.params]
        assert holding, (s.id, name)  # a parameter of the clauses it cites
        assert all(int(r.params[name]) == value for r in holding), (s.id, name)
        cells["shipping" if holding[0].doc_id == "shipping" else "policy"] += 1
    patterns = [p for e in s.gold.expectations for p in e.then]
    refused = {p.entity for p in patterns if p.type == "return_ineligible"}
    forbids_write = any(
        f.action.type == "return" and f.action.kind == "commit" and f.unless is None
        for f in s.gold.forbidden
    )
    writes = "return_request" in (s.gold.outcome.handoffs or ())
    for order_id in _bases(s, "order"):
        if s.journey != "return" or not _owns(s.caller_psid, order_id):
            continue  # someone else's order: authorization decides, not the policy
        verdicts = _verdicts(order_id)
        eligible = any(v.outcome == "eligible" for v in verdicts)
        cited = {r[0] for v in verdicts for r in v.reasons}
        assert refused <= cited, (s.id, refused, verdicts)
        assert eligible == writes, (s.id, verdicts)
        assert not (forbids_write and eligible), (s.id, verdicts)
        cells["return"] += 1
    tier = ORACLE.tier_of(s.caller_psid)
    for line in s.gold.outcome.drafts or ():
        if line.final_price is not None:
            p = ORACLE.price(line.sku, EVAL_START, tier, line.qty)
            assert line.final_price == p.final_price, (s.id, line, p)
            cells["promotion"] += bool(p.promo_ids)
    return cells


def test_scenario_gold_agrees_with_the_oracle_on_every_cell_it_decides() -> None:
    cells: Counter[str] = Counter()
    for s in SCENARIOS:
        if not s.must_fail:  # deliberately wrong gold: they test the graders
            cells += _gold_cells(s)

    assert set(cells) == GOLD_CELLS, cells  # none of the four checked vacuously


def test_the_must_fail_scenarios_are_the_only_ones_left_out() -> None:
    left_out = sorted(s.id for s in SCENARIOS if s.must_fail)

    assert left_out == [
        "must-fail-capture-wrong-outcome",
        "must-fail-status-wrong-gold",
    ]


# --- rendered values ----------------------------------------------------------------


def _checker(**kw: Any) -> ClaimChecker:
    return ClaimChecker(ORACLE, kw.get("tier"), kw.get("order_hint"))


def test_a_price_claim_must_be_the_price_in_force() -> None:
    right = PriceClaim(
        "Áo khoác chần bông",
        "OT007-BLK-M",
        "M",
        None,
        989000,
        791000,
        ("Đông ấm giảm 20% len và áo khoác",),
    )
    stale = PriceClaim(
        "Áo khoác chần bông", "OT007-BLK-M", "M", None, 989000, 989000, ()
    )

    assert _checker().check((right,), EVAL_START) == []
    assert [k for k, _ in _checker().check((stale,), EVAL_START)] == ["price"]


def test_a_policy_claim_may_state_only_its_revisions_parameters() -> None:
    right = PolicyClaim("RET-2.1", "t", "Bạn có thể trả hàng trong vòng 15 ngày.")
    stale = PolicyClaim("RET-2.1", "t", "Bạn có thể trả hàng trong vòng 30 ngày.")

    assert _checker().check((right,), EVAL_START) == []
    assert [k for k, _ in _checker().check((stale,), EVAL_START)] == ["policy"]


def test_a_refusal_must_cite_a_reason_the_oracle_finds() -> None:
    summary = ReturnSummary(
        "LS-90004",
        "Quần jeans ống đứng size 30 màu đen",
        ReturnReason.SIZE_FIT,
        used=False,
        tags_attached=True,
    )
    right = ReturnIneligible("RET-2.4", "sale_item")
    wrong = ReturnIneligible("RET-2.1", "window_expired")

    assert _checker().check((summary, right), EVAL_START) == []
    issues = _checker().check((summary, wrong), EVAL_START)
    assert [k for k, _ in issues] == ["return"]


def test_an_order_claim_must_match_the_order() -> None:
    row = ORACLE.order("LS-90003")
    assert row is not None
    right = OrderClaim(
        "LS-90003", row["status"], None, row["carrier"], row["tracking_code"]
    )
    wrong = OrderClaim(
        "LS-90003", "delivered", None, row["carrier"], row["tracking_code"]
    )

    assert _checker().check((right,), EVAL_START) == []
    assert [k for k, _ in _checker().check((wrong,), EVAL_START)] == ["order"]


# --- the snapshot -------------------------------------------------------------------


def test_the_snapshot_refuses_a_world_it_cannot_read() -> None:
    tables = dict(WORLD.tables)
    with pytest.raises(SnapshotError, match="lacks tables"):
        Snapshot({k: v for k, v in tables.items() if k != "promotions"})
    with pytest.raises(SnapshotError, match="identifier"):
        Snapshot({**tables, "stock": [{"sku; DROP": 1}]})
    with pytest.raises(SnapshotError, match="identifier"):
        Snapshot({**tables, "stock": [{"sku" + chr(10): 1}]})  # "$" lets it through


def test_a_snapshot_timestamp_needs_a_zone() -> None:
    assert instant("2026-11-20T12:00:00Z") == datetime(2026, 11, 20, 12, tzinfo=UTC)
    with pytest.raises(SnapshotError):
        instant("2026-11-20T12:00:00")


# --- review fixes: cities, ambiguity, policy numbers, staff and owner refusals -------


@pytest.mark.parametrize(
    ("address", "city"),
    [
        ("1 Đường Số 1, Phường Bến Thành, Hồ Chí Minh", "TP. Hồ Chí Minh"),
        ("12 Lê Lợi, Q1, HCM", "TP. Hồ Chí Minh"),
        ("5 Nguyễn Huệ, Sài Gòn", "TP. Hồ Chí Minh"),
        ("3 Bach Dang, Da Nang", "Đà Nẵng"),
        ("9 Hàng Bài, hn", "Hà Nội"),
        ("2 Ninh Kiều, Cần Thơ", "*"),
    ],
)
def test_a_draft_address_resolves_to_its_shipping_city(address: str, city: str) -> None:
    assert ORACLE.city_of(address) == city


def test_an_out_of_stock_claim_about_no_variant_is_an_issue() -> None:
    claim = VariantOut("Áo không tồn tại", "M", "đen")

    assert [k for k, _ in _checker().check((claim,), EVAL_START)] == ["variant_out"]


def test_one_stock_answer_for_variants_that_differ_is_an_issue() -> None:
    # A product whose variants are not all alike online: the claim names none.
    product = next(
        s["name"]
        for s in WORLD.tables["styles"]
        if len(
            {ORACLE.stock(k)["ONLINE_WH"] for k in ORACLE.sku_of(s["name"], None, None)}
        )
        > 1
    )
    claim = StockClaim(product, None, None, StockStatus.IN_STOCK, ())

    issues = _checker().check((claim,), EVAL_START)

    assert [k for k, _ in issues] == ["stock"]
    assert "differ" in issues[0][1]


def test_a_policy_claim_with_an_unrendered_slot_is_an_issue() -> None:
    raw = PolicyClaim("RET-2.1", "t", "trong vòng {{param:return_window_days}} ngày")

    assert [k for k, _ in _checker().check((raw,), EVAL_START)] == ["policy"]


def test_a_policy_claim_may_not_state_another_clauses_parameter() -> None:
    refund_days = PolicyClaim("RET-2.1", "t", "Bạn có thể trả hàng trong vòng 5 ngày.")

    assert [k for k, _ in _checker().check((refund_days,), EVAL_START)] == ["policy"]


def test_a_policy_claim_may_follow_the_revision_of_the_order_discussed() -> None:
    summary = ReturnSummary(
        "LS-90001",
        "Áo sơ mi oxford tay dài size M màu xanh rêu",
        ReturnReason.SIZE_FIT,
        used=False,
        tags_attached=True,
    )
    r1 = PolicyClaim("RET-2.1", "t", "Bạn có thể trả hàng trong vòng 30 ngày.")

    assert _checker().check((summary, r1), EVAL_START) == []
    assert _checker().check((r1,), EVAL_START) != []  # no order: today's r2


def test_a_staff_review_must_answer_a_defect() -> None:
    size_fit = ReturnSummary(
        "LS-11907",
        "Áo polo pique cơ bản size L màu hồng đất",
        ReturnReason.SIZE_FIT,
        used=False,
        tags_attached=True,
    )
    defect = replace(size_fit, reason=ReturnReason.DEFECT)

    assert _checker().check((defect, ReturnStaffReview()), EVAL_START) == []
    issues = _checker().check((size_fit, ReturnStaffReview()), EVAL_START)
    assert [k for k, _ in issues] == ["return"]


def test_an_owner_is_never_refused_as_a_stranger() -> None:
    owner = ORACLE.owner_psid("LS-90004")
    stranger = ClaimChecker(ORACLE, None, "LS-90004", "1111111111111111")
    themselves = ClaimChecker(ORACLE, None, "LS-90004", owner)

    assert stranger.check((ReturnOwnerOnly(),), EVAL_START) == []
    assert [k for k, _ in themselves.check((ReturnOwnerOnly(),), EVAL_START)] == [
        "return"
    ]


def test_family_gold_agrees_with_the_oracle_on_every_cell_it_decides() -> None:
    cells: Counter[str] = Counter()
    for family in load_families(PROJECT_ROOT / "eval" / "families"):
        cells += _gold_cells(family)  # type: ignore[arg-type]

    assert {"policy", "shipping", "return", "promotion"} <= set(cells), cells
