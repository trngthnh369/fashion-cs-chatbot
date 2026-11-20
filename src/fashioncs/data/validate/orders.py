"""Checks that re-derive every order and customer figure from the source rules."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from datetime import date, datetime

from fashioncs.data import spec
from fashioncs.data.catalog import (
    Catalog,
    is_vip,
    kept_spend,
    sale_items_refundable,
    shipping_fee,
    tier_for_spend,
)
from fashioncs.data.dataset import Dataset, Row, parse_utc, vn_date
from fashioncs.data.validate.issues import Issue
from fashioncs.domain.promotions import resolve_price
from fashioncs.knowledge.sources import KnowledgeBase


def _group(rows: list[Row], key: str) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def check_orders(dataset: Dataset, kb: KnowledgeBase) -> Iterator[Issue]:
    """Replay the history in ``placed_at`` order, as the generator priced it."""
    t = dataset.tables
    catalog = Catalog(t)
    customers = {c["customer_id"]: c for c in t["customers"]}
    lines_by_order = _group(t["order_lines"], "order_id")
    events_by_order = _group(t["order_events"], "order_id")
    history: dict[str, list[Row]] = defaultdict(list)
    for order in sorted(t["orders"], key=lambda o: (o["placed_at"], o["order_id"])):
        placed = parse_utc(order["placed_at"])
        earlier = history[order["customer_id"]]
        tier = tier_for_spend(kept_spend(earlier, placed), kb, vn_date(placed))
        earlier.append(order)
        if order["customer_tier_at_order"] != tier:
            yield Issue(
                "ORDER_TIER",
                order["order_id"],
                f"tier {order['customer_tier_at_order']} != {tier}",
            )
        lines = lines_by_order.get(order["order_id"], [])
        yield from _check_lines(catalog, order, lines, tier, placed)
        customer = customers[order["customer_id"]]
        yield from _check_totals(catalog, kb, order, lines, customer["city"], placed)
        yield from _check_return_policy(kb, order, lines, placed)
        yield from _check_timeline(order, events_by_order.get(order["order_id"], []))
    yield from _check_customer_stats(t["customers"], history, kb, dataset.as_of)


def _check_lines(
    catalog: Catalog, order: Row, lines: list[Row], tier: str, placed: datetime
) -> Iterator[Issue]:
    oid = order["order_id"]
    if not lines:
        yield Issue("ORDER_NO_LINES", oid, "order has no lines")
    for line in lines:
        try:
            list_price = catalog.list_price(line["sku"], placed)
        except LookupError as exc:
            yield Issue("ORDER_PRICE", oid, str(exc))
            continue
        resolution = resolve_price(
            list_price,
            catalog.promotions,
            at=placed,
            item=catalog.item(line["sku"]),
            tier=tier,
            qty=line["qty"],
        )
        where = f"{oid}#{line['line_no']}"
        expected = (list_price, resolution.final_price)
        if (line["list_price"], line["unit_price"]) != expected:
            yield Issue("ORDER_LINE_PRICE", where, "price mismatch")
        applied = [a.promo_id for a in resolution.applied]
        if (line["promo_ids"], line["sale_item"]) != (
            applied,
            catalog.is_sale(resolution),
        ):
            yield Issue(
                "ORDER_LINE_PROMOS",
                where,
                f"promos {line['promo_ids']} sale={line['sale_item']}, "
                f"expected {applied}",
            )


def _check_totals(
    catalog: Catalog,
    kb: KnowledgeBase,
    order: Row,
    lines: list[Row],
    city: str,
    placed: datetime,
) -> Iterator[Issue]:
    subtotal = sum(line["unit_price"] * line["qty"] for line in lines)
    discount = sum((ln["list_price"] - ln["unit_price"]) * ln["qty"] for ln in lines)
    try:
        fee, rule_id, free = shipping_fee(
            catalog,
            kb,
            city=city,
            method=order["shipping_method"],
            subtotal=subtotal,
            at=placed,
        )
    except LookupError as exc:
        yield Issue("ORDER_SHIPPING", order["order_id"], str(exc))
        return
    expected = (subtotal, discount, fee, rule_id, free, subtotal + fee)
    actual = (
        order["subtotal_vnd"],
        order["discount_vnd"],
        order["shipping_fee_vnd"],
        order["shipping_rule_id"],
        order["free_shipping_applied"],
        order["total_vnd"],
    )
    if expected != actual:
        yield Issue("ORDER_TOTALS", order["order_id"], f"{actual} != {expected}")


def _check_return_policy(
    kb: KnowledgeBase, order: Row, lines: list[Row], placed: datetime
) -> Iterator[Issue]:
    """A seeded return must be one the policy in force allowed.

    The seeded history models no manufacturing defects, so a returned order holding
    a sale item is only consistent under a revision that refunds sale items.
    """
    if order["status"] != "returned" or not any(ln["sale_item"] for ln in lines):
        return
    if not sale_items_refundable(kb, vn_date(placed)):
        yield Issue(
            "RETURN_VS_POLICY",
            order["order_id"],
            "sale item returned under a revision that refuses it",
        )


def _check_timeline(order: Row, events: list[Row]) -> Iterator[Issue]:
    oid = order["order_id"]
    ordered = sorted(events, key=lambda e: e["event_id"])
    if not ordered or ordered[0]["event"] != "placed":
        yield Issue("TIMELINE", oid, "first event must be 'placed'")
        return
    if ordered[0]["at"] != order["placed_at"]:
        yield Issue("TIMELINE", oid, "placed event differs from placed_at")
    times = [e["at"] for e in ordered]
    if times != sorted(times):
        yield Issue("TIMELINE", oid, "events are not in time order")
    if spec.EVENT_STATUS.get(ordered[-1]["event"]) != order["status"]:
        yield Issue("TIMELINE", oid, f"status {order['status']} != last event")
    for column, name in (("delivered_at", "delivered"), ("returned_at", "returned")):
        at = next((e["at"] for e in ordered if e["event"] == name), None)
        if order[column] != at:
            yield Issue("TIMELINE", oid, f"{column} disagrees with the {name} event")


def _check_customer_stats(
    customers: list[Row], history: dict[str, list[Row]], kb: KnowledgeBase, as_of: str
) -> Iterator[Issue]:
    day = date.fromisoformat(as_of)
    cutoff = spec.history_cutoff(day)
    for customer in customers:
        own = history.get(customer["customer_id"], [])
        spend = kept_spend(own, cutoff)
        expected = (
            spend,
            tier_for_spend(spend, kb, day),
            is_vip(spend, kb, day),
            len(own),
        )
        actual = (
            customer["lifetime_value_vnd"],
            customer["tier"],
            customer["vip"],
            customer["order_count"],
        )
        if expected != actual:
            yield Issue(
                "CUSTOMER_STATS", customer["customer_id"], f"{actual} != {expected}"
            )
