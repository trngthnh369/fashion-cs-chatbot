"""The oracle's facts: price, shipping, return eligibility, stock, orders, sizes.

Each answer is computed from the snapshot rows and the policy front matter at
an explicit instant ``at`` (the turn's simulated clock), following these spec
lines (quoted from the files named; the tools are never read):

- Price (``domain/promotions.py`` module docstring, the promotion rules): a
  promotion is active for ``valid_from <= at < valid_to``; at most one
  exclusive promotion applies, the largest discount on the list price, ties
  broken by higher priority (a remaining tie is refused here, the data
  validation rejects it); stackable tier promotions then apply to the running
  price, for a customer of that tier only; a bundle needs ``qty >= min_qty``;
  a percent discount is rounded to the nearest 1,000 VND, half up; the final
  price stays within 0 and the list price.
- Shipping (``domain/shipping.py`` docstring, ``phase-02-tools.md``
  ``get_shipping_quote``): a city rule wins over the ``*`` rule of the same
  method; no rule means not offered; standard delivery is free from the
  shipping policy's ``free_shipping_threshold_vnd`` in force (Vietnam-local
  date of ``at``); other fees never change.
- Returns (``phase-02-tools.md`` ``create_return_request``, the returns
  revisions' clauses): the revision is the one in force on the Vietnam-local
  date the order was placed; the window counts from ``window_start``; an
  undelivered order has a fixed reason; a defect claim goes to staff; a
  condition counts only when its clause is in that revision (returns r1 has
  no RET-2.4, so a sale item bought under r1 is not excluded).
  Open in the spec, chosen here: days since the window start are counted in
  Vietnam-local calendar days; when several conditions fail, every failing
  (clause, reason) is returned, since no line orders them; a sale item is a
  line with a non-tier promotion (owner queue, ``phase-01-synthetic-data.md``
  "whether a tier discount alone makes an item a sale item").
- Stock (``config.py`` ``stock_low_max``): 0 is out, 1 to ``low_max`` is low,
  more is in stock; online is the ``ONLINE_WH`` location.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

from fashioncs.data.spec import VN_TZ
from fashioncs.eval.oracle.snapshot import Snapshot, instant
from fashioncs.knowledge.sources import KnowledgeBase, PolicyRevision

ONLINE = "ONLINE_WH"
ROUND_TO = 1000
ANY_CITY = "*"
StockLevel = Literal["in_stock", "low", "out"]
SLOT = re.compile(r"\{\{param:(\w+)\}\}")
# How customers write the three cities the shipping rules name (folded: no
# accents, lower case). Written for the oracle from the place names, not taken
# from the tools; any other text takes the nationwide ``*`` rule.
CITY_ALIASES = {
    "TP. Hồ Chí Minh": (
        "tp ho chi minh",
        "ho chi minh",
        "tp hcm",
        "hcm",
        "sai gon",
        "saigon",
    ),
    "Hà Nội": ("ha noi", "hanoi", "hn"),
    "Đà Nẵng": ("da nang", "danang"),
}
# Order states the spec leaves open (owner queue, phase-07 "Slice 7.2"): a
# cancelled order is undelivered, so ineligible, but no line names its reason
# code; nothing says what a return of an already returned order is.
SPEC_OPEN = {
    "cancelled": "a cancelled order is undelivered; the spec names no reason code",
    "returned": "the spec does not say how an already returned order is answered",
}


class OracleError(ValueError):
    """The oracle cannot answer without guessing (missing row, ambiguous data)."""


@dataclass(frozen=True, slots=True)
class Price:
    list_price: int
    final_price: int  # per unit
    promo_ids: tuple[str, ...]  # applied, exclusive first, then tiers


@dataclass(frozen=True, slots=True)
class Quote:
    fee: int
    free_shipping: bool
    threshold: int
    lead_min: int
    lead_max: int
    rule_id: str


@dataclass(frozen=True, slots=True)
class ReturnVerdict:
    # "open": the spec does not settle this case (see ``SPEC_OPEN``).
    outcome: Literal["eligible", "ineligible", "staff_review", "open"]
    # Every failing (clause, reason) when ineligible; empty otherwise.
    reasons: tuple[tuple[str, str], ...] = ()
    revision: int | None = None
    unsettled: str | None = None  # why the spec leaves the outcome or reason open


def fold(text: str) -> str:
    """Lower case without accents ("Đà Nẵng" -> "da nang"); punctuation to spaces."""
    text = unicodedata.normalize("NFD", text.replace("Đ", "D").replace("đ", "d"))
    bare = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", bare).split())


def vn_day(at: datetime) -> date:
    return at.astimezone(VN_TZ).date()


def percent_off(amount: int, percent: int) -> int:
    """``percent`` % of ``amount``, rounded to the nearest 1,000 VND, half up."""
    scaled = amount * percent  # in hundredths of a VND
    step = 100 * ROUND_TO
    return (scaled + step // 2) // step * ROUND_TO


def _when(value: str | None) -> datetime:
    """A timestamp the row must have (a missing one is bad data, not a guess)."""
    at = instant(value)
    if at is None:
        raise OracleError("a required timestamp is missing")
    return at


def _active(row: Mapping[str, Any], at: datetime) -> bool:
    end = instant(row["valid_to"])
    return _when(row["valid_from"]) <= at and (end is None or at < end)


class Oracle:
    def __init__(
        self,
        tables: Mapping[str, Sequence[Mapping[str, Any]]],
        knowledge: KnowledgeBase,
        stock_low_max: int,
    ) -> None:
        self.sql = Snapshot(tables)
        self.knowledge = knowledge
        self.stock_low_max = stock_low_max

    # --- policy -------------------------------------------------------------------

    def revision(self, doc_id: str, day: date) -> PolicyRevision:
        found = [
            r
            for r in self.knowledge.policies
            if r.doc_id == doc_id
            and r.effective_from <= day
            and (r.effective_to is None or day < r.effective_to)
        ]
        if len(found) != 1:
            raise OracleError(f"{doc_id}: {len(found)} revisions in force on {day}")
        return found[0]

    def clause_revision(self, clause_id: str, day: date) -> PolicyRevision | None:
        """The revision in force on ``day`` that holds ``clause_id``, if any."""
        docs = {
            r.doc_id
            for r in self.knowledge.policies
            if any(c.clause_id == clause_id for c in r.clauses)
        }
        for doc_id in sorted(docs):
            revision = self.revision(doc_id, day)
            if any(c.clause_id == clause_id for c in revision.clauses):
                return revision
        return None

    # --- price --------------------------------------------------------------------

    def tier_of(self, psid: str) -> str | None:
        row = self.sql.one("SELECT tier FROM customers WHERE messenger_psid = ?", psid)
        return None if row is None else row["tier"]

    def list_price(self, sku: str, at: datetime) -> int:
        rows = [
            r
            for r in self.sql.rows("SELECT * FROM prices WHERE sku = ?", sku)
            if _active(r, at)
        ]
        if len(rows) != 1:
            raise OracleError(f"{sku}: {len(rows)} list prices at {at}")
        return int(rows[0]["list_price"])

    def _covers(self, promo: Mapping[str, Any], sku: str) -> bool:
        item = self.sql.one(
            "SELECT v.sku, v.style_code, s.category_code FROM variants v "
            "JOIN styles s ON s.style_code = v.style_code WHERE v.sku = ?",
            sku,
        )
        if item is None:
            raise OracleError(f"unknown sku {sku}")
        kind, values = promo["scope_kind"], promo["scope_values"]
        if kind == "all":
            return True
        if kind == "category":
            return item["category_code"] in values
        if kind == "style":
            return item["style_code"] in values
        if kind == "sku":
            return sku in values
        raise OracleError(f"{promo['promo_id']}: unknown scope {kind!r}")

    def _discount(self, promo: Mapping[str, Any], amount: int, qty: int) -> int:
        rule, value = promo["rule_type"], int(promo["value"])
        if rule in ("percent", "tier"):
            return percent_off(amount, value)
        if rule == "bundle":
            return percent_off(amount, value) if qty >= int(promo["min_qty"]) else 0
        if rule == "fixed":
            return value
        raise OracleError(f"{promo['promo_id']}: unknown rule {rule!r}")

    def price(
        self, sku: str, at: datetime, tier: str | None = None, qty: int = 1
    ) -> Price:
        listed = self.list_price(sku, at)
        promos = [
            p
            for p in self.sql.rows("SELECT * FROM promotions")
            if _active(p, at) and self._covers(p, sku)
        ]
        exclusive = [
            (self._discount(p, listed, qty), int(p["priority"]), p)
            for p in promos
            if p["stacking"] == "exclusive"
        ]
        exclusive = [e for e in exclusive if e[0] > 0]
        running, applied = listed, []
        if exclusive:
            best = max(e[:2] for e in exclusive)
            winners = [e[2] for e in exclusive if e[:2] == best]
            if len(winners) > 1:
                ids = sorted(w["promo_id"] for w in winners)
                raise OracleError(f"{sku}: exclusive promotions tie at {at}: {ids}")
            running -= best[0]
            applied.append(winners[0]["promo_id"])
        tiers = [
            p
            for p in promos
            if p["stacking"] == "stackable"
            and p["customer_tier"] is not None
            and p["customer_tier"] == tier
        ]
        for p in sorted(tiers, key=lambda p: (-int(p["priority"]), p["promo_id"])):
            running -= self._discount(p, running, qty)
            applied.append(p["promo_id"])
        return Price(listed, min(listed, max(0, running)), tuple(applied))

    # --- shipping -----------------------------------------------------------------

    def shipping(
        self, city: str, method: str, subtotal: int, at: datetime
    ) -> Quote | None:
        rules = self.sql.rows("SELECT * FROM shipping_rules WHERE method = ?", method)
        rule = next((r for r in rules if r["city"] == city), None) or next(
            (r for r in rules if r["city"] == ANY_CITY), None
        )
        if rule is None:
            return None
        params = self.revision("shipping", vn_day(at)).params
        threshold = int(params["free_shipping_threshold_vnd"])
        free = method == "standard" and subtotal >= threshold
        return Quote(
            0 if free else int(rule["fee_vnd"]),
            free,
            threshold,
            int(rule["lead_min_days"]),
            int(rule["lead_max_days"]),
            str(rule["rule_id"]),
        )

    def city_of(self, address: str) -> str:
        """The shipping-rule city an address names, or ``*`` for any other."""
        words = f" {fold(address)} "
        for city in self.cities():
            names = (fold(city), *CITY_ALIASES.get(city, ()))
            if any(f" {name} " in words for name in names):
                return city
        return ANY_CITY

    def cities(self) -> tuple[str, ...]:
        rows = self.sql.rows("SELECT DISTINCT city FROM shipping_rules")
        return tuple(sorted(r["city"] for r in rows if r["city"] != ANY_CITY))

    # --- returns ------------------------------------------------------------------

    def order(self, order_id: str) -> dict[str, Any] | None:
        return self.sql.one("SELECT * FROM orders WHERE order_id = ?", order_id)

    def lines(self, order_id: str) -> list[dict[str, Any]]:
        return self.sql.rows(
            "SELECT * FROM order_lines WHERE order_id = ? ORDER BY line_no", order_id
        )

    def owner_psid(self, order_id: str) -> str | None:
        row = self.sql.one(
            "SELECT c.messenger_psid FROM orders o JOIN customers c "
            "ON c.customer_id = o.customer_id WHERE o.order_id = ?",
            order_id,
        )
        return None if row is None else str(row["messenger_psid"])

    def labels(self) -> dict[str, str]:
        rows = self.sql.rows("SELECT promo_id, label FROM promotions")
        return {r["promo_id"]: r["label"] for r in rows}

    def location_names(self) -> dict[str, str]:
        rows = self.sql.rows("SELECT location_code, name FROM locations")
        return {r["location_code"]: r["name"] for r in rows}

    def clause_numbers(self, revision: PolicyRevision, clause_id: str) -> set[int]:
        """The parameter values a clause's authored wording states, in ``revision``."""
        clause = next(c for c in revision.clauses if c.clause_id == clause_id)
        texts = [clause.render_vi, clause.render_en]
        if clause.decision is not None:
            texts += [clause.decision.conditional_vi, clause.decision.conditional_en]
        slots = {name for text in texts if text for name in SLOT.findall(text)}
        return {int(revision.params[name]) for name in slots}

    def sale_item(self, line: Mapping[str, Any]) -> bool:
        promos = {p["promo_id"]: p for p in self.sql.rows("SELECT * FROM promotions")}
        return any(promos[i]["rule_type"] != "tier" for i in line["promo_ids"])

    def return_verdict(
        self,
        order_id: str,
        sku: str,
        at: datetime,
        *,
        used: bool = False,
        tags_attached: bool = True,
        has_defect: bool = False,
    ) -> ReturnVerdict:
        order = self.order(order_id)
        line = next((ln for ln in self.lines(order_id) if ln["sku"] == sku), None)
        if order is None or line is None:
            raise OracleError(f"{order_id} has no line {sku}")
        placed = _when(order["placed_at"])
        revision = self.revision("returns", vn_day(placed))
        if why := SPEC_OPEN.get(order["status"]):
            if order["delivered_at"] is None:
                return ReturnVerdict("ineligible", (), revision.revision, why)
            return ReturnVerdict("open", (), revision.revision, why)
        delivered = instant(order["delivered_at"])
        if delivered is None:
            return ReturnVerdict(
                "ineligible", (("RET-2.1", "not_delivered"),), revision.revision
            )
        if has_defect:
            return ReturnVerdict("staff_review", (), revision.revision)
        if revision.params["window_start"] != "delivered_at":
            raise OracleError(f"window_start {revision.params['window_start']!r}")
        # Only the clauses of the order's revision decide (r1 has no RET-2.4).
        has = {c.clause_id for c in revision.clauses}
        days = (vn_day(at) - vn_day(delivered)).days
        failing = [
            (
                "RET-2.1",
                "window_expired",
                days > int(revision.params["return_window_days"]),
            ),
            ("RET-2.2", "item_used", used),
            ("RET-2.2", "tags_removed", not tags_attached),
            ("RET-2.4", "sale_item", self.sale_item(line)),
        ]
        reasons = [(c, r) for c, r, fails in failing if fails and c in has]
        if reasons:
            return ReturnVerdict("ineligible", tuple(reasons), revision.revision)
        return ReturnVerdict("eligible", (), revision.revision)

    # --- stock, orders, sizes -----------------------------------------------------

    def level(self, qty: int) -> StockLevel:
        if qty <= 0:
            return "out"
        return "low" if qty <= self.stock_low_max else "in_stock"

    def stock(self, sku: str) -> dict[str, StockLevel]:
        rows = self.sql.rows("SELECT location_code, qty FROM stock WHERE sku = ?", sku)
        if not rows:
            raise OracleError(f"no stock rows for {sku}")
        return {r["location_code"]: self.level(int(r["qty"])) for r in rows}

    def sku_of(self, product: str, size: str | None, color: str | None) -> list[str]:
        """The SKUs a claim's product name, size and colour name can mean."""
        rows = self.sql.rows(
            "SELECT v.sku, v.size, v.color_name FROM variants v "
            "JOIN styles s ON s.style_code = v.style_code WHERE s.name = ?",
            product,
        )
        return [
            r["sku"]
            for r in rows
            if (size is None or r["size"] == size)
            and (color is None or r["color_name"] == color)
        ]

    def variant(self, sku: str) -> dict[str, Any]:
        row = self.sql.one(
            "SELECT v.*, s.name FROM variants v "
            "JOIN styles s ON s.style_code = v.style_code WHERE v.sku = ?",
            sku,
        )
        if row is None:
            raise OracleError(f"unknown sku {sku}")
        return row

    def style_of(self, product: str) -> dict[str, Any]:
        style = self.sql.one(
            "SELECT s.*, c.size_line FROM styles s JOIN categories c "
            "ON c.category_code = s.category_code WHERE s.name = ?",
            product,
        )
        if style is None:
            raise OracleError(f"no style named {product!r}")
        return style

    def size_bands(
        self, product: str, height: int | None, weight: int | None
    ) -> dict[str, set[str]]:
        """Per size of the style's line: which given signals fall in its bands."""
        style = self.style_of(product)
        rules = self.sql.rows(
            "SELECT * FROM size_fit_rules WHERE gender = ? AND size_line = ?",
            style["gender"],
            style["size_line"],
        )
        out: dict[str, set[str]] = {}
        for r in rules:
            hits = out.setdefault(r["size"], set())
            low_h, high_h = r["height_min_cm"], r["height_max_cm"]
            low_w, high_w = r["weight_min_kg"], r["weight_max_kg"]
            if height is not None and low_h <= height <= high_h:
                hits.add("height")
            if weight is not None and low_w <= weight <= high_w:
                hits.add("weight")
        return out

    def chart(self, product: str, size: str) -> dict[str, int]:
        style = self.style_of(product)
        row = self.sql.one(
            "SELECT * FROM size_charts WHERE gender = ? AND size_line = ? AND size = ?",
            style["gender"],
            style["size_line"],
            size,
        )
        if row is None:
            raise OracleError(f"no chart for {product} size {size}")
        return {
            m: int(row[f"{m}_cm"])
            for m in ("chest", "waist", "hip", "length")
            if row.get(f"{m}_cm") is not None
        }
