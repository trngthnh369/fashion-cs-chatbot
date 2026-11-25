"""Every value a sent reply rendered, checked against the oracle at the turn's clock.

``ClaimChecker.check`` takes the typed segments of one sent reply
(``RunOutcome.said``) and returns ``(kind, detail)`` issues; the graders turn
them into ``fact:<kind>`` failures. The match over ``Segment`` is exhaustive
(``assert_never``): a new value-bearing segment cannot go unchecked silently.
Segments with no value (asks, phrases, templates, acknowledgements) yield
nothing. This module reads the engine's segment types only; the values come
from ``facts.Oracle``.

A claim that names no single variant (no SKU, and a size or colour left out)
passes only when every variant it can mean has the same value; otherwise the
customer was told one answer for things that differ, an issue in itself.

Not checked, and why: a draft or return id (a write's own result); the
estimated delivery date of an order beyond the stored ``eta``; which clause a
policy question should cite (that is retrieval, graded by its golden set); a
size recommended on fewer than two body signals (it may rest on the usual size,
which the claim does not carry); a staff review with no return summary before
it; ``QuantityLimit.limit`` (the write tool's schema) and ``ProductsFound``
names (search candidates, not facts). The return being discussed is the last
summary of the run, never reset.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import assert_never

from fashioncs.engine.render import Ask, PolicyClaim, PriceClaim, Segment
from fashioncs.engine.service_claims import OrderClaim, Phrase, SizeClaim, StockClaim
from fashioncs.engine.write_claims import (
    AbuseWarning,
    ComplaintHandedOff,
    ComplaintHeard,
    DraftAck,
    DraftSummary,
    InjectionRedirect,
    ProductsFound,
    QuantityLimit,
    RateNotice,
    ReturnAck,
    ReturnIneligible,
    ReturnOwnerOnly,
    ReturnStaffReview,
    ReturnSummary,
    ShopWillReply,
    StaffWillHelp,
    VariantOut,
    VipGreeting,
    WriteReceived,
)
from fashioncs.eval.oracle.facts import ONLINE, Oracle, OracleError, vn_day
from fashioncs.eval.oracle.snapshot import instant
from fashioncs.eval.scenarios import mentions

Issue = tuple[str, str]  # (kind, detail): graded as ``fact:<kind>``
# The segments that carry a value, and the kind their issues are graded under.
VALUE_KINDS: dict[type, str] = {
    PriceClaim: "price",
    PolicyClaim: "policy",
    StockClaim: "stock",
    SizeClaim: "size",
    OrderClaim: "order",
    DraftSummary: "draft",
    VariantOut: "variant_out",
    ReturnSummary: "return",
    ReturnAck: "return",
    ReturnIneligible: "return",
    ReturnStaffReview: "return",
    ReturnOwnerOnly: "return",
}
# Kinds no scenario reaches yet, and why (reported, never silent; a test holds
# every kind reached or named here, ``tests/integration/test_scenarios.py``).
VALUE_GAPS: dict[str, str] = {
    "variant_out": "no scenario orders an out-of-stock variant (row 1 is a unit test)",
}
DEFECT = "defect"  # the return reason a staff review answers
NUMBER = re.compile(r"\d[\d.,]*\d|\d")


def numbers(text: str) -> set[int]:
    """The amounts a text states ("500.000đ" and "15 ngày" give 500000 and 15)."""
    return {int(re.sub(r"[.,]", "", m)) for m in NUMBER.findall(text)}


@dataclass
class ClaimChecker:
    """One scenario run's checker: it remembers the return being discussed."""

    oracle: Oracle
    tier: str | None  # the verified caller's tier (prices are per customer)
    order_hint: str | None = None  # the order the customer named, if any
    caller: str | None = None  # the verified sender's psid (owner-only refusals)
    _return: ReturnSummary | None = field(default=None, init=False)
    # Value-bearing segments checked, by kind: a test shows each kind is reached.
    checked: Counter[str] = field(default_factory=Counter, init=False)

    def check(self, said: tuple[Segment, ...], at: datetime) -> list[Issue]:
        issues: list[Issue] = []
        for segment in said:
            if kind := VALUE_KINDS.get(type(segment)):
                self.checked[kind] += 1
            try:
                issues += self._segment(segment, at)
            except OracleError as exc:
                issues.append(("oracle", f"{type(segment).__name__}: {exc}"))
        return issues

    def _segment(self, segment: Segment, at: datetime) -> list[Issue]:
        match segment:
            case PriceClaim():
                return self._price(segment, at)
            case PolicyClaim():
                return self._policy(segment, at)
            case StockClaim():
                return self._stock(segment)
            case SizeClaim():
                return self._size(segment)
            case OrderClaim():
                return self._order(segment)
            case DraftSummary():
                return self._draft(segment, at)
            case VariantOut():
                return self._variant_out(segment)
            case ReturnSummary():
                self._return = segment
                return self._return_summary(segment)
            case ReturnAck() | ReturnIneligible():
                return self._return_decision(segment, at)
            case ReturnStaffReview():
                return self._staff_review()
            case ReturnOwnerOnly():
                return self._owner_only()
            case (
                Ask()
                | Phrase()
                | DraftAck()
                | QuantityLimit()
                | StaffWillHelp()
                | ProductsFound()
                | ComplaintHeard()
                | ComplaintHandedOff()
                | AbuseWarning()
                | RateNotice()
                | InjectionRedirect()
                | VipGreeting()
                | ShopWillReply()
                | WriteReceived()
            ):
                return []
            case _:
                assert_never(segment)

    # --- catalog ------------------------------------------------------------------

    def _skus(self, product: str, size: str | None, color: str | None) -> list[str]:
        found = self.oracle.sku_of(product, size, color)
        if not found and color is not None:  # a colour may be named by its code
            coded = self.oracle.sku_of(product, size, None)
            found = [s for s in coded if self.oracle.variant(s)["color_code"] == color]
        return found

    def _price(self, c: PriceClaim, at: datetime) -> list[Issue]:
        skus = [c.sku] if c.sku else self._skus(c.product, c.size, c.color)
        if not skus:
            return [("price", f"{c.product} {c.size} {c.color}: no such SKU")]
        labels = self.oracle.labels()
        options = set()
        for sku in skus:
            p = self.oracle.price(sku, at, self.tier)
            options.add(
                (p.list_price, p.final_price, tuple(labels[i] for i in p.promo_ids))
            )
        if len(options) > 1:  # the claim names no single variant, and they differ
            return [("price", f"{c.product}: one price for {skus}, which differ")]
        shown = (c.list_price, c.final_price, c.promotions)
        if shown != options.pop():
            return [("price", f"{c.product} {skus}: {shown} is not the price in force")]
        return []

    def _stock(self, c: StockClaim) -> list[Issue]:
        names = self.oracle.location_names()
        skus = self._skus(c.product, c.size, c.color)
        if not skus:
            return [("stock", f"{c.product} {c.size} {c.color}: no such SKU")]
        options = set()
        for sku in skus:
            levels = self.oracle.stock(sku)
            stores = frozenset(  # the stores; the online warehouse is ``online``
                names[code]
                for code, lv in levels.items()
                if lv != "out" and code != ONLINE
            )
            options.add((levels.get(ONLINE), stores))
        if len(options) > 1:
            return [
                ("stock", f"{c.product}: one stock answer for {skus}, which differ")
            ]
        if (c.online.value, frozenset(c.stores)) != options.pop():
            return [
                (
                    "stock",
                    f"{c.product} {skus}: online {c.online.value}, stores "
                    f"{sorted(c.stores)} is not the stock",
                )
            ]
        return []

    def _size(self, c: SizeClaim) -> list[Issue]:
        bands = self.oracle.size_bands(c.product, c.height_cm, c.weight_kg)
        issues: list[Issue] = []
        if c.size not in bands:
            return [("size", f"{c.product}: {c.size} is not in its size line")]
        best = max(len(h) for h in bands.values())
        both = c.height_cm is not None and c.weight_kg is not None
        if both and not c.hedged and len(bands[c.size]) != best:
            held = sorted(bands[c.size])
            issues.append(("size", f"{c.size} holds {held}, another holds {best}"))
        chart = self.oracle.chart(c.product, c.size)
        if wrong := [(m, v) for m, v in c.measurements if chart.get(m) != v]:
            issues.append(("size", f"{c.size} measurements {wrong} != chart {chart}"))
        return issues

    def _variant_out(self, c: VariantOut) -> list[Issue]:
        skus = self._skus(c.product, c.size, c.color)
        if not skus:
            return [("variant_out", f"{c.product} {c.size} {c.color}: no such SKU")]
        if all(self.oracle.stock(s).get(ONLINE) == "out" for s in skus):
            return []
        return [("variant_out", f"{c.product} {c.size} {c.color} is stocked online")]

    # --- orders and drafts --------------------------------------------------------

    def _order(self, c: OrderClaim) -> list[Issue]:
        row = self.oracle.order(c.order_id)
        if row is None:
            return [("order", f"{c.order_id} does not exist")]
        got = (c.status, c.carrier, c.tracking_code)
        want = (row["status"], row["carrier"], row["tracking_code"])
        issues = [] if got == want else [("order", f"{c.order_id}: {got} != {want}")]
        if c.eta is not None and str(c.eta) != str(row["eta"])[:10]:
            issues.append(("order", f"{c.order_id}: eta {c.eta} != {row['eta']}"))
        return issues

    def _draft(self, c: DraftSummary, at: datetime) -> list[Issue]:
        issues: list[Issue] = []
        subtotal = 0
        for line in c.lines:
            skus = self._skus(line.product, line.size, line.color)
            if len(skus) != 1:
                issues.append(
                    (
                        "draft",
                        f"{line.product} {line.size} {line.color}: {len(skus)} SKUs",
                    )
                )
                continue
            p = self.oracle.price(skus[0], at, self.tier, line.qty)
            if (p.list_price, p.final_price) != (line.list_price, line.final_price):
                issues.append(
                    (
                        "draft",
                        f"{skus[0]}: {line.list_price}/{line.final_price}"
                        f" != {p.list_price}/{p.final_price}",
                    )
                )
            subtotal += p.final_price * line.qty
        city = self.oracle.city_of(c.address)
        quote = self.oracle.shipping(city, c.method.value, subtotal, at)
        if quote is None:
            return [*issues, ("draft", f"{c.method.value} is not offered in {city}")]
        if c.shipping_fee != quote.fee:
            issues.append(("draft", f"fee {c.shipping_fee} != {quote.fee} ({city})"))
        if c.total != subtotal + quote.fee:
            issues.append(("draft", f"total {c.total} != {subtotal + quote.fee}"))
        return issues

    # --- policy and returns -------------------------------------------------------

    def _policy(self, c: PolicyClaim, at: datetime) -> list[Issue]:
        """The numbers stated must be the clause's own parameters, in the revision
        in force today or, when an order is being discussed, on its order date
        (a return follows its order's revision)."""
        days = [vn_day(at)]
        if (order_id := self._order_in_scope()) and (
            row := self.oracle.order(order_id)
        ):
            placed = instant(row["placed_at"])
            if placed is not None:
                days.append(vn_day(placed))
        revisions = [
            r for d in days if (r := self.oracle.clause_revision(c.clause_id, d))
        ]
        if not revisions:
            return [("policy", f"{c.clause_id} is not in force on {days[0]}")]
        if "{{" in c.text:  # a slot the reply never filled: no number to check
            return [("policy", f"{c.clause_id} shows an unrendered parameter slot")]
        stated = numbers(c.text)
        if any(stated <= self.oracle.clause_numbers(r, c.clause_id) for r in revisions):
            return []
        return [
            (
                "policy",
                f"{c.clause_id} states {sorted(stated)}, not its parameters "
                f"in r{[r.revision for r in revisions]}",
            )
        ]

    def _order_in_scope(self) -> str | None:
        return self._return.order_id if self._return else self.order_hint

    def _return_line(self, order_id: str, item: str | None) -> list[str]:
        """The order's lines the summary's item names (all of them with no item).

        The item reads "<product> size <size> màu <colour>": a line matches when
        its product name, size and colour name are all in it.
        """
        lines = self.oracle.lines(order_id)
        if item is None:
            return [ln["sku"] for ln in lines]
        out = []
        for ln in lines:
            v = self.oracle.variant(ln["sku"])
            words = (v["name"], v["size"], v["color_name"])
            if item.startswith(v["name"]) and all(mentions(item, w) for w in words):
                out.append(ln["sku"])
        return out

    def _return_summary(self, c: ReturnSummary) -> list[Issue]:
        if self.oracle.order(c.order_id) is None:
            return [("return", f"{c.order_id} does not exist")]
        if not self._return_line(c.order_id, c.item):
            return [("return", f"{c.order_id} has no line {c.item!r}")]
        return []

    def _staff_review(self) -> list[Issue]:
        """A defect claim goes to staff; a summary with another reason must not."""
        if self._return is not None and self._return.reason.value != DEFECT:
            reason = self._return.reason.value
            return [("return", f"{self._return.order_id} sent to staff for {reason}")]
        return []

    def _owner_only(self) -> list[Issue]:
        """Owner-only refusals are for someone else's order (or an unknown one)."""
        order_id = self._order_in_scope()
        owner = self.oracle.owner_psid(order_id) if order_id else None
        if owner is not None and owner == self.caller:
            return [("return", f"{order_id}: its owner was refused as a stranger")]
        return []

    def _return_decision(
        self, c: ReturnAck | ReturnIneligible, at: datetime
    ) -> list[Issue]:
        summary = self._return
        order_id = self._order_in_scope()
        if order_id is None:
            return [("return", "a return decision with no order named")]
        item = summary.item if summary else None
        used = summary.used if summary else False
        tags = summary.tags_attached if summary else True
        verdicts = [
            self.oracle.return_verdict(order_id, sku, at, used=used, tags_attached=tags)
            for sku in self._return_line(order_id, item)
        ]
        if any(v.outcome == "open" for v in verdicts):
            return []  # the spec does not settle it: nothing to check against
        if isinstance(c, ReturnAck):
            if any(v.outcome == "eligible" for v in verdicts):
                return []
            return [("return", f"{order_id} written as eligible: {verdicts}")]
        cited = (c.clause_id, c.reason_code)
        if any(v.outcome == "ineligible" and v.unsettled for v in verdicts):
            return []  # ineligible, with a reason code the spec does not name
        if any(v.outcome == "ineligible" and cited in v.reasons for v in verdicts):
            return []
        return [("return", f"{order_id} refused with {cited}: oracle {verdicts}")]
