"""Order history simulation: timelines, pricing, shipping and customer stats.

Orders are first drawn as skeletons (customer, time, lines, method, timeline), then
priced in ``placed_at`` order, so each order's loyalty tier comes from the
customer's orders delivered (and not returned) before it was placed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

from fashioncs.data import spec
from fashioncs.data.catalog import (
    Catalog,
    is_vip,
    kept_spend,
    sale_items_refundable,
    shipping_fee,
    tier_for_spend,
)
from fashioncs.data.dataset import Row, iso_utc, vn_date
from fashioncs.domain.promotions import resolve_price
from fashioncs.domain.shipping import ShippingRule
from fashioncs.knowledge.sources import KnowledgeBase

CUTOFF = spec.history_cutoff(spec.AS_OF)
VIP_ORDERS = (18, 26)
VIP_LINES = (2, 4)
LINE_COUNTS = (1, 2, 3)
LINE_COUNT_WEIGHTS = (0.6, 0.3, 0.1)
SECOND_UNIT_SHARE = 0.15
NO_ORDER_SHARE = 0.2
PICKUP_SHARE = 0.15
EXPRESS_SHARE = 0.15
MESSENGER_SHARE = 0.6
OUTCOMES = (("cancelled", 0.07), ("delivery_failed", 0.03), ("returned", 0.04))
RETURN_DELAY_DAYS = (3, 12)
TRACKING_DIGITS = 10
FIRST_ORDER_NUMBER = 10_001
CARRIER_FOR_METHOD = {"express": "Lanh Express", "standard": "Partner Post"}
TRACKING_PREFIX = {"Lanh Express": "LX", "Partner Post": "PP"}
FIXTURE_SIZE_SUFFIXES = ("-M", "-30", "-28")
FIXTURE_STEPS = (("confirmed", 1), ("packed", 8), ("shipped", 20))  # hours after


@dataclass(slots=True)
class _Skeleton:
    customer: Row
    placed: datetime
    lines: list[tuple[str, int]]
    method: str
    channel: str
    events: list[tuple[str, datetime]]
    lead_max: int
    order_id: str = ""
    note: str | None = None


def simulate_orders(
    rng: random.Random, knowledge: KnowledgeBase, tables: dict[str, list[Row]]
) -> tuple[list[Row], list[Row], list[Row]]:
    """Return ``(orders, order_lines, order_events)``; fills customer stats in place."""
    catalog = Catalog(tables)
    customers = tables["customers"]
    by_id = {c["customer_id"]: c for c in customers}
    styles = sorted(catalog.styles)
    variants_by_style: dict[str, list[str]] = {}
    for sku in sorted(catalog.variants):
        style_code = catalog.variants[sku]["style_code"]
        variants_by_style.setdefault(style_code, []).append(sku)

    skeletons = _fixture_skeletons(
        catalog, by_id[spec.FIXTURE_CUSTOMER_ID], variants_by_style
    )
    vip_ids, owners = _order_owners(rng, customers, len(skeletons))
    start = spec.vn_datetime(spec.HISTORY_START)
    for customer_id in owners:
        placed = (start + (CUTOFF - start) * rng.random()).replace(microsecond=0)
        skeletons.append(
            _random_skeleton(
                rng,
                catalog,
                by_id[customer_id],
                placed,
                customer_id in vip_ids,
                styles,
                variants_by_style,
            )
        )
    skeletons.sort(key=lambda s: (s.placed, s.order_id, s.customer["customer_id"]))
    next_number = FIRST_ORDER_NUMBER
    for skeleton in skeletons:
        if not skeleton.order_id:
            skeleton.order_id = f"LS-{next_number}"
            next_number += 1
    return _price_all(rng, catalog, knowledge, skeletons, customers)


def _order_owners(
    rng: random.Random, customers: list[Row], fixture_count: int
) -> tuple[frozenset[str], list[str]]:
    """VIP customer ids, and one customer id per random order to draw."""
    candidates = [
        c["customer_id"]
        for c in customers
        if c["customer_id"] != spec.FIXTURE_CUSTOMER_ID
    ]
    vip_ids = frozenset(rng.sample(candidates, spec.VIP_COUNT))
    owners: list[str] = []
    for customer_id in sorted(vip_ids):
        owners += [customer_id] * rng.randint(*VIP_ORDERS)
    regular = [c["customer_id"] for c in customers if c["customer_id"] not in vip_ids]
    weights = [
        0.0 if rng.random() < NO_ORDER_SHARE else rng.paretovariate(2.0)
        for _ in regular
    ]
    remaining = spec.ORDER_COUNT - fixture_count - len(owners)
    if remaining < 0:
        raise ValueError(
            f"VIP and fixture orders ({fixture_count + len(owners)}) exceed "
            f"ORDER_COUNT ({spec.ORDER_COUNT})"
        )
    owners += rng.choices(regular, weights=weights, k=remaining)
    return vip_ids, owners


def _price_all(
    rng: random.Random,
    catalog: Catalog,
    knowledge: KnowledgeBase,
    skeletons: list[_Skeleton],
    customers: list[Row],
) -> tuple[list[Row], list[Row], list[Row]]:
    """Price in ``placed_at`` order so each tier sees only earlier orders."""
    orders: list[Row] = []
    lines: list[Row] = []
    events: list[Row] = []
    history: dict[str, list[Row]] = {}
    for skeleton in skeletons:
        own = history.setdefault(skeleton.customer["customer_id"], [])
        order, order_lines = _price(rng, catalog, knowledge, skeleton, own)
        own.append(order)
        orders.append(order)
        lines += order_lines
        events += [
            {
                "event_id": f"{order['order_id']}-{n + 1:02d}",
                "order_id": order["order_id"],
                "event": name,
                "at": iso_utc(at),
            }
            for n, (name, at) in enumerate(skeleton.events)
        ]
    _customer_stats(customers, history, knowledge)
    orders.sort(key=lambda o: o["order_id"])
    lines.sort(key=lambda line: (line["order_id"], line["line_no"]))
    events.sort(key=lambda e: e["event_id"])
    return orders, lines, events


def _shipping_rule(catalog: Catalog, city: str, method: str) -> ShippingRule:
    rule = catalog.shipping_rule(city, method)
    if rule is None:
        raise LookupError(f"no {method} shipping rule for {city}")
    return rule


def _random_skeleton(
    rng: random.Random,
    catalog: Catalog,
    customer: Row,
    placed: datetime,
    vip: bool,
    styles: list[str],
    variants_by_style: dict[str, list[str]],
) -> _Skeleton:
    if vip:
        line_count = rng.randint(*VIP_LINES)
    else:
        line_count = rng.choices(LINE_COUNTS, weights=LINE_COUNT_WEIGHTS)[0]
    chosen: dict[str, int] = {}
    while len(chosen) < line_count:
        sku = rng.choice(variants_by_style[rng.choice(styles)])
        chosen[sku] = 2 if rng.random() < SECOND_UNIT_SHARE else 1
    method = "standard"
    roll = rng.random()
    if roll < PICKUP_SHARE and customer["city"] in spec.STORE_FOR_CITY:
        method = "store_pickup"
    elif roll < PICKUP_SHARE + EXPRESS_SHARE and catalog.shipping_rule(
        customer["city"], "express"
    ):
        method = "express"
    rule = _shipping_rule(catalog, customer["city"], method)
    events = _timeline(rng, placed, method, rule.lead_min_days, rule.lead_max_days)
    channel = "messenger" if rng.random() < MESSENGER_SHARE else "web"
    return _Skeleton(
        customer=customer,
        placed=placed,
        lines=sorted(chosen.items()),
        method=method,
        channel=channel,
        events=events,
        lead_max=rule.lead_max_days,
    )


def _hours(rng: random.Random, low: float, high: float) -> timedelta:
    return timedelta(seconds=int(rng.uniform(low, high) * 3600))


def _outcome(rng: random.Random, method: str) -> str:
    roll = rng.random()
    threshold = 0.0
    for name, share in OUTCOMES:
        threshold += share
        if roll < threshold:
            # A pickup is handed over in store: it cannot fail delivery or come back
            # through a carrier.
            if method == "store_pickup" and name != "cancelled":
                return "delivered"
            return name
    return "delivered"


def _timeline(
    rng: random.Random, placed: datetime, method: str, lead_min: int, lead_max: int
) -> list[tuple[str, datetime]]:
    outcome = _outcome(rng, method)
    confirmed = placed + _hours(rng, 0.3, 6)
    planned: list[tuple[str, datetime]] = [("placed", placed)]
    if outcome == "cancelled":
        planned.append(("confirmed", confirmed))
        planned.append(("cancelled", confirmed + _hours(rng, 1, 12)))
    else:
        packed = confirmed + _hours(rng, 3, 20)
        planned += [("confirmed", confirmed), ("packed", packed)]
        handed = packed + _hours(rng, 2, 24)
        lead = timedelta(days=rng.randint(lead_min, lead_max)) + _hours(rng, 2, 10)
        if method == "store_pickup":
            planned += [("ready_for_pickup", handed), ("delivered", handed + lead)]
        else:
            planned.append(("shipped", handed))
            final = "delivery_failed" if outcome == "delivery_failed" else "delivered"
            planned.append((final, handed + lead))
            if outcome == "returned":
                delay = timedelta(days=rng.randint(*RETURN_DELAY_DAYS))
                planned.append(("returned", handed + lead + delay))
    return [(name, at) for name, at in planned if at <= CUTOFF]


def _fixture_skeletons(
    catalog: Catalog, customer: Row, variants_by_style: dict[str, list[str]]
) -> list[_Skeleton]:
    skeletons: list[_Skeleton] = []
    rule = _shipping_rule(catalog, customer["city"], "standard")
    for fixture in spec.FIXTURE_ORDERS:
        style = min(
            code
            for code, row in catalog.styles.items()
            if row["category_code"] == fixture.category and row["active"]
        )
        skus = variants_by_style[style]
        sku = next((s for s in skus if s.endswith(FIXTURE_SIZE_SUFFIXES)), skus[0])
        placed = fixture.placed
        events = [("placed", placed)]
        events += [(name, placed + timedelta(hours=h)) for name, h in FIXTURE_STEPS]
        if fixture.delivered is not None:
            events.append(("delivered", fixture.delivered))
        skeletons.append(
            _Skeleton(
                customer=customer,
                placed=placed,
                lines=[(sku, 1)],
                method="standard",
                channel="messenger",
                events=events,
                lead_max=rule.lead_max_days,
                order_id=fixture.order_id,
                note=fixture.purpose,
            )
        )
    return skeletons


def _price(
    rng: random.Random,
    catalog: Catalog,
    knowledge: KnowledgeBase,
    skeleton: _Skeleton,
    earlier: list[Row],
) -> tuple[Row, list[Row]]:
    placed = skeleton.placed
    tier = tier_for_spend(kept_spend(earlier, placed), knowledge, vn_date(placed))
    line_rows = _price_lines(catalog, skeleton, tier)
    _drop_refused_return(knowledge, skeleton, line_rows)
    subtotal = sum(line["unit_price"] * line["qty"] for line in line_rows)
    discount = sum(
        (line["list_price"] - line["unit_price"]) * line["qty"] for line in line_rows
    )
    customer = skeleton.customer
    fee, rule_id, free = shipping_fee(
        catalog,
        knowledge,
        city=customer["city"],
        method=skeleton.method,
        subtotal=subtotal,
        at=placed,
    )
    times = dict(skeleton.events)
    order = {
        "order_id": skeleton.order_id,
        "customer_id": customer["customer_id"],
        "channel": skeleton.channel,
        "status": spec.EVENT_STATUS[skeleton.events[-1][0]],
        "placed_at": iso_utc(placed),
        "delivered_at": iso_utc(times["delivered"]) if "delivered" in times else None,
        "returned_at": iso_utc(times["returned"]) if "returned" in times else None,
        "shipping_method": skeleton.method,
        "fulfilment_location": (
            spec.STORE_FOR_CITY[customer["city"]]
            if skeleton.method == "store_pickup"
            else spec.ONLINE_WH
        ),
        "recipient_name": customer["display_name"],
        "recipient_phone": customer["phone"],
        "ship_street": customer["street"],
        "ship_ward": customer["ward"],
        "ship_city": customer["city"],
        "customer_tier_at_order": tier,
        "subtotal_vnd": subtotal,
        "discount_vnd": discount,
        "shipping_fee_vnd": fee,
        "shipping_rule_id": rule_id,
        "free_shipping_applied": free,
        "total_vnd": subtotal + fee,
        **_delivery_fields(rng, skeleton, times),
        "note": skeleton.note,
    }
    return order, line_rows


def _price_lines(catalog: Catalog, skeleton: _Skeleton, tier: str) -> list[Row]:
    rows: list[Row] = []
    for line_no, (sku, qty) in enumerate(skeleton.lines, start=1):
        list_price = catalog.list_price(sku, skeleton.placed)
        resolution = resolve_price(
            list_price,
            catalog.promotions,
            at=skeleton.placed,
            item=catalog.item(sku),
            tier=tier,
            qty=qty,
        )
        rows.append(
            {
                "order_id": skeleton.order_id,
                "line_no": line_no,
                "sku": sku,
                "qty": qty,
                "list_price": list_price,
                "unit_price": resolution.final_price,
                "promo_ids": [a.promo_id for a in resolution.applied],
                "sale_item": catalog.is_sale(resolution),
                # The seeded history has no exchanges; the bot increments this.
                "exchange_count": 0,
            }
        )
    return rows


def _drop_refused_return(
    knowledge: KnowledgeBase, skeleton: _Skeleton, lines: list[Row]
) -> None:
    """Keep the history consistent with the policy: no refund the policy refuses.

    The timeline is drawn before pricing; a return drawn for an order holding a
    sale item, placed while sale items are not refundable, becomes a kept order.
    The seeded history models no manufacturing defects (the policy's exception).
    """
    if skeleton.events[-1][0] != "returned":
        return
    if not any(line["sale_item"] for line in lines):
        return
    if not sale_items_refundable(knowledge, vn_date(skeleton.placed)):
        skeleton.events.pop()


def _delivery_fields(
    rng: random.Random, skeleton: _Skeleton, times: dict[str, datetime]
) -> Row:
    carrier = CARRIER_FOR_METHOD.get(skeleton.method) if "shipped" in times else None
    tracking = None
    if carrier is not None:
        number = rng.randrange(10**TRACKING_DIGITS)
        tracking = f"{TRACKING_PREFIX[carrier]}{number:0{TRACKING_DIGITS}d}"
    handed = times.get("shipped") or times.get("ready_for_pickup")
    eta = None
    if handed is not None:
        eta = (vn_date(handed) + timedelta(days=skeleton.lead_max)).isoformat()
    return {"carrier": carrier, "tracking_code": tracking, "eta": eta}


def _customer_stats(
    customers: list[Row], history: dict[str, list[Row]], knowledge: KnowledgeBase
) -> None:
    for customer in customers:
        own = history.get(customer["customer_id"], [])
        spend = kept_spend(own, CUTOFF)
        customer["lifetime_value_vnd"] = spend
        customer["tier"] = tier_for_spend(spend, knowledge, spec.AS_OF)
        customer["vip"] = is_vip(spend, knowledge, spec.AS_OF)
        customer["order_count"] = len(own)
        customer["last_order_at"] = max((o["placed_at"] for o in own), default=None)
