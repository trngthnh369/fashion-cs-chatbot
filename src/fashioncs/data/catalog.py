"""Read-side helpers over dataset rows, shared by the order simulator and validation.

Keeping one implementation of "list price at a time", "promotions for an item" and
"shipping fee" means the validator checks the *data* against the same rules the
tools will use, while unit tests pin the rules themselves.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime

from fashioncs.data.dataset import Row, parse_utc, vn_date
from fashioncs.domain.promotions import (
    Item,
    PriceResolution,
    Promotion,
    RuleType,
    ScopeKind,
    Stacking,
    lowest_price,
)
from fashioncs.domain.shipping import Method, ShippingRule, find_rule, quote
from fashioncs.knowledge.sources import KnowledgeBase

TIERS = ("member", "silver", "gold")


def promotion_from_row(row: Row) -> Promotion:
    """Typed promotion from a dataset row; ``Promotion`` validates the values."""
    return Promotion(
        promo_id=row["promo_id"],
        label=row["label"],
        rule_type=RuleType(row["rule_type"]),
        value=row["value"],
        scope_kind=ScopeKind(row["scope_kind"]),
        scope_values=frozenset(row["scope_values"]),
        valid_from=parse_utc(row["valid_from"]),
        valid_to=parse_utc(row["valid_to"]) if row["valid_to"] else None,
        stacking=Stacking(row["stacking"]),
        priority=row["priority"],
        min_qty=row["min_qty"],
        customer_tier=row["customer_tier"],
    )


@dataclass(frozen=True, slots=True)
class PriceWindow:
    """One list price over the half-open range ``[valid_from, valid_to)``."""

    list_price: int
    valid_from: datetime
    valid_to: datetime | None

    def covers(self, at: datetime) -> bool:
        return self.valid_from <= at and (self.valid_to is None or at < self.valid_to)


class Catalog:
    """Indexes over catalog rows."""

    def __init__(self, tables: dict[str, list[Row]]) -> None:
        self.styles = {s["style_code"]: s for s in tables["styles"]}
        self.variants = {v["sku"]: v for v in tables["variants"]}
        self.promotions = tuple(promotion_from_row(p) for p in tables["promotions"])
        self.exclusive_ids = frozenset(
            p.promo_id for p in self.promotions if p.stacking is Stacking.EXCLUSIVE
        )
        self.shipping_rules = tuple(
            shipping_rule_from_row(r) for r in tables["shipping_rules"]
        )
        self._prices: dict[str, list[PriceWindow]] = defaultdict(list)
        for row in tables["prices"]:
            self._prices[row["sku"]].append(
                PriceWindow(
                    row["list_price"],
                    parse_utc(row["valid_from"]),
                    parse_utc(row["valid_to"]) if row["valid_to"] else None,
                )
            )

    def item(self, sku: str) -> Item:
        """The promotion-scope view of a SKU."""
        variant = self.variants[sku]
        style = self.styles[variant["style_code"]]
        return Item(
            sku=sku,
            style_code=style["style_code"],
            category_code=style["category_code"],
        )

    def price_windows(self, sku: str) -> list[PriceWindow]:
        """Every list-price window of ``sku``, in row order."""
        return self._prices.get(sku, [])

    def list_price(self, sku: str, at: datetime) -> int:
        """The list price in force at ``at``; raises if none or several match."""
        matches = [w for w in self.price_windows(sku) if w.covers(at)]
        if len(matches) != 1:
            raise LookupError(f"{sku}: {len(matches)} prices at {at.isoformat()}")
        return matches[0].list_price

    def paid_floor(
        self, style_code: str, at: datetime, tier: str | None = None
    ) -> int | None:
        """Lowest price paid for any SKU of the style at ``at`` (promotions applied)."""
        priced = [
            (self.item(sku), w.list_price)
            for sku, v in self.variants.items()
            if v["style_code"] == style_code
            for w in self.price_windows(sku)
            if w.covers(at)
        ]
        return lowest_price(priced, self.promotions, at=at, tier=tier)

    def is_sale(self, resolution: PriceResolution) -> bool:
        """A line is a sale item when an exclusive (sale) promotion priced it.

        Stackable loyalty-tier discounts alone do not make an item a sale item.
        """
        return any(a.promo_id in self.exclusive_ids for a in resolution.applied)

    def shipping_rule(self, city: str, method: str) -> ShippingRule | None:
        """City-specific rule first, then the ``*`` fallback; None if not offered."""
        return find_rule(self.shipping_rules, city, _method(method))


def _method(name: str) -> Method:
    """Unknown method names are data errors, reported like a missing rule."""
    try:
        return Method(name)
    except ValueError as exc:
        raise LookupError(f"unknown shipping method {name!r}") from exc


def shipping_rule_from_row(row: Row) -> ShippingRule:
    """Typed shipping rule from a dataset row."""
    return ShippingRule(
        rule_id=row["rule_id"],
        city=row["city"],
        method=Method(row["method"]),
        fee_vnd=row["fee_vnd"],
        lead_min_days=row["lead_min_days"],
        lead_max_days=row["lead_max_days"],
    )


def tier_for_spend(spend: int, knowledge: KnowledgeBase, day: date) -> str:
    """Loyalty tier for a delivered-and-kept spend, per the revision in force."""
    params = knowledge.revision_at("loyalty", day).params
    if spend >= int(params["gold_threshold_vnd"]):
        return "gold"
    if spend >= int(params["silver_threshold_vnd"]):
        return "silver"
    return "member"


def is_vip(spend: int, knowledge: KnowledgeBase, day: date) -> bool:
    """VIP status for a delivered-and-kept spend, per the revision in force."""
    params = knowledge.revision_at("loyalty", day).params
    return spend >= int(params["vip_threshold_vnd"])


def kept_spend(orders: list[Row], at: datetime) -> int:
    """Subtotal of orders delivered before ``at`` and not returned before ``at``."""
    total = 0
    for order in orders:
        delivered = order["delivered_at"]
        if delivered is None or parse_utc(delivered) >= at:
            continue
        returned = order["returned_at"]
        if returned is not None and parse_utc(returned) < at:
            continue
        total += order["subtotal_vnd"]
    return total


def shipping_fee(
    catalog: Catalog,
    knowledge: KnowledgeBase,
    *,
    city: str,
    method: str,
    subtotal: int,
    at: datetime,
) -> tuple[int, str, bool]:
    """``(fee, rule_id, free_shipping_applied)`` for an order placed at ``at``."""
    threshold = int(
        knowledge.revision_at("shipping", vn_date(at)).params[
            "free_shipping_threshold_vnd"
        ]
    )
    result = quote(
        catalog.shipping_rules,
        city=city,
        method=_method(method),
        subtotal_vnd=subtotal,
        free_threshold_vnd=threshold,
    )
    if result is None:
        raise LookupError(f"no {method} shipping to {city}")
    return result.fee_vnd, result.rule.rule_id, result.free_shipping_applied


def sale_items_refundable(knowledge: KnowledgeBase, day: date) -> bool:
    """False when the returns revision in force refuses refunds on sale items.

    Read from the typed decision rules (a ``sale_item`` condition with an
    ``ineligible`` outcome), not from a clause id, so a new revision keeps working.
    """
    for clause in knowledge.revision_at("returns", day).clauses:
        decision = clause.decision
        if decision is None:
            continue
        for outcome in decision.outcomes:
            if outcome.result == "ineligible" and any(
                c.cond == "sale_item" and c.value is True for c in outcome.when
            ):
                return False
    return True
